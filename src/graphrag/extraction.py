from __future__ import annotations

import hashlib
import re
from collections import Counter
from itertools import combinations

from graphrag.llm import OllamaClient
from graphrag.schemas import Claim, Entity, Relationship, TextUnit


ENTITY_PATTERN = re.compile(r"\b(?:[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*|[A-Z]{2,})\b")
STOP_WORDS = {
    "The",
    "This",
    "That",
    "A",
    "An",
    "And",
    "Or",
    "But",
    "No",
    "St",
    "Plate",
    "Produced",
    "Contents",
    "Project Gutenberg",
    "Foundation",
    "Credits",
    "Release",
}


class HybridGraphExtractor:
    def __init__(self, llm_client: OllamaClient | None, mode: str = "hybrid") -> None:
        self.llm_client = llm_client
        self.mode = mode

    def enrich_text_units(self, text_units: list[TextUnit]) -> tuple[list[TextUnit], dict[str, Entity], dict[str, Relationship], list[Claim]]:
        entities: dict[str, Entity] = {}
        relationships: dict[str, Relationship] = {}
        claims: list[Claim] = []
        enriched_units: list[TextUnit] = []

        for unit in text_units:
            payload = self._extract_payload(unit.text)
            enriched_units.append(
                TextUnit(
                    text_unit_id=unit.text_unit_id,
                    document_id=unit.document_id,
                    order=unit.order,
                    text=unit.text,
                    summary=payload["summary"],
                    start_word=unit.start_word,
                    end_word=unit.end_word,
                )
            )

            unit_entity_ids: dict[str, str] = {}
            for item in payload["entities"]:
                name = item["name"].strip()
                if not name:
                    continue
                entity_id = self._make_id(name)
                unit_entity_ids[name] = entity_id
                entity = entities.setdefault(
                    entity_id,
                    Entity(
                        entity_id=entity_id,
                        name=name,
                        entity_type=item.get("entity_type", "concept"),
                        description=item.get("description", ""),
                        text_unit_ids=[],
                    ),
                )
                if unit.text_unit_id not in entity.text_unit_ids:
                    entity.text_unit_ids.append(unit.text_unit_id)
                if item.get("description") and len(item["description"]) > len(entity.description):
                    entity.description = item["description"]

            if payload["relationships"]:
                for item in payload["relationships"]:
                    source_id = unit_entity_ids.get(item["source"]) or self._make_id(item["source"])
                    target_id = unit_entity_ids.get(item["target"]) or self._make_id(item["target"])
                    relationship_id = self._make_id(f"{source_id}:{target_id}:{item.get('relation', 'related_to')}")
                    relationship = relationships.setdefault(
                        relationship_id,
                        Relationship(
                            relationship_id=relationship_id,
                            source_entity_id=source_id,
                            target_entity_id=target_id,
                            relation=item.get("relation", "related_to"),
                            description=item.get("description", ""),
                            weight=float(item.get("weight", 1.0)),
                            text_unit_ids=[],
                        ),
                    )
                    relationship.weight += 0.5
                    if unit.text_unit_id not in relationship.text_unit_ids:
                        relationship.text_unit_ids.append(unit.text_unit_id)
            else:
                for source_name, target_name in combinations(sorted(unit_entity_ids.keys()), 2):
                    source_id = unit_entity_ids[source_name]
                    target_id = unit_entity_ids[target_name]
                    relationship_id = self._make_id(f"{source_id}:{target_id}:co_occurs")
                    relationship = relationships.setdefault(
                        relationship_id,
                        Relationship(
                            relationship_id=relationship_id,
                            source_entity_id=source_id,
                            target_entity_id=target_id,
                            relation="co_occurs",
                            description=f"{source_name} and {target_name} appear together in the same text unit.",
                            weight=0.0,
                            text_unit_ids=[],
                        ),
                    )
                    relationship.weight += 1.0
                    if unit.text_unit_id not in relationship.text_unit_ids:
                        relationship.text_unit_ids.append(unit.text_unit_id)

            for item in payload["claims"]:
                claims.append(
                    Claim(
                        claim_id=self._make_id(f"{unit.text_unit_id}:{item['subject']}:{item['object']}:{item['claim_type']}"),
                        subject=item["subject"],
                        object=item["object"],
                        claim_type=item.get("claim_type", "statement"),
                        status=item.get("status", "observed"),
                        evidence=item.get("evidence", unit.text[:240]),
                        text_unit_id=unit.text_unit_id,
                    )
                )

        return enriched_units, entities, relationships, claims

    def _extract_payload(self, text: str) -> dict:
        if self.llm_client and self.mode in {"ollama", "hybrid"}:
            try:
                payload = self.llm_client.generate_json(
                    (
                        "You extract a GraphRAG payload from source text. "
                        "Return strict JSON with keys summary, entities, relationships, claims. "
                        "entities: list of {name, entity_type, description}. "
                        "relationships: list of {source, target, relation, description, weight}. "
                        "claims: list of {subject, object, claim_type, status, evidence}."
                    ),
                    (
                        "Keep the summary under 50 words. Only include information directly supported by the text.\n"
                        f"Text:\n{text}"
                    ),
                )
                return {
                    "summary": payload.get("summary", text[:160]),
                    "entities": payload.get("entities", []),
                    "relationships": payload.get("relationships", []),
                    "claims": payload.get("claims", []),
                }
            except Exception:
                if self.mode == "ollama":
                    raise
        return self._rule_payload(text)

    def _rule_payload(self, text: str) -> dict:
        raw_entities = [match.group(0).strip() for match in ENTITY_PATTERN.finditer(text)]
        ranked = [
            name
            for name, _ in Counter(raw_entities).most_common(12)
            if name not in STOP_WORDS and len(name) > 2 and not name.isupper()
        ]
        entities = [
            {
                "name": name,
                "entity_type": "person" if " " in name else "concept",
                "description": f"{name} is explicitly mentioned in the source text.",
            }
            for name in ranked
        ]
        relationships = [
            {
                "source": source,
                "target": target,
                "relation": "co_occurs",
                "description": f"{source} and {target} appear in the same text segment.",
                "weight": 1.0,
            }
            for source, target in combinations(ranked[:6], 2)
        ]
        claims = []
        if ranked:
            claims.append(
                {
                    "subject": ranked[0],
                    "object": ranked[1] if len(ranked) > 1 else "document",
                    "claim_type": "statement",
                    "status": "observed",
                    "evidence": text[:240],
                }
            )
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        summary = sentences[0][:240] if sentences and sentences[0] else text[:240]
        return {
            "summary": summary,
            "entities": entities,
            "relationships": relationships,
            "claims": claims,
        }

    @staticmethod
    def _make_id(value: str) -> str:
        return hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
