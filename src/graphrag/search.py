from __future__ import annotations

from graphrag.embeddings import HashingEmbedder
from graphrag.llm import OllamaClient
from graphrag.milvus_store import MilvusStore
from graphrag.schemas import Claim, Community, CommunitySummary, Entity, Relationship, SearchResult, TextUnit


class SearchEngine:
    def __init__(
        self,
        embedder: HashingEmbedder,
        milvus_store: MilvusStore,
        text_units: list[TextUnit],
        entities: dict[str, Entity],
        relationships: dict[str, Relationship],
        claims: list[Claim],
        communities: list[Community],
        community_summaries: list[CommunitySummary],
        llm_client: OllamaClient | None,
    ) -> None:
        self.embedder = embedder
        self.milvus_store = milvus_store
        self.text_units = {item.text_unit_id: item for item in text_units}
        self.entities = entities
        self.relationships = relationships
        self.claims = claims
        self.communities = {item.community_id: item for item in communities}
        self.community_summaries = {item.community_id: item for item in community_summaries}
        self.llm_client = llm_client

    def local_search(self, question: str, top_k: int = 5) -> SearchResult:
        vector = self.embedder.encode(question)
        text_hits = self.milvus_store.search("text_units", vector, top_k, ["id", "document_id", "summary", "text"])
        entity_hits = self.milvus_store.search("entities", vector, top_k, ["id", "name", "entity_type", "description"])

        supporting_text_units = []
        supporting_entities = []
        entity_ids = set()
        entity_names = set()

        for hit in text_hits:
            payload = hit["entity"]
            supporting_text_units.append(
                {
                    "text_unit_id": payload["id"],
                    "score": round(hit["distance"], 4),
                    "summary": payload["summary"],
                    "text": payload["text"],
                }
            )
        for hit in entity_hits:
            payload = hit["entity"]
            supporting_entities.append(
                {
                    "entity_id": payload["id"],
                    "score": round(hit["distance"], 4),
                    "name": payload["name"],
                    "entity_type": payload["entity_type"],
                    "description": payload["description"],
                }
            )
            entity_ids.add(payload["id"])
            entity_names.add(payload["name"])

        supporting_relationships = [
            relationship.to_dict()
            for relationship in self.relationships.values()
            if relationship.source_entity_id in entity_ids or relationship.target_entity_id in entity_ids
        ][:top_k]
        supporting_claims = [
            claim.to_dict()
            for claim in self.claims
            if claim.subject in entity_names or claim.object in entity_names
        ][:top_k]

        answer = self._local_answer(question, supporting_text_units, supporting_entities, supporting_relationships, supporting_claims)
        return SearchResult(
            mode="local",
            question=question,
            answer=answer,
            supporting_text_units=supporting_text_units,
            supporting_entities=supporting_entities,
            supporting_relationships=supporting_relationships,
            supporting_claims=supporting_claims,
            supporting_communities=[],
        )

    def global_search(self, question: str, community_limit: int = 5) -> SearchResult:
        vector = self.embedder.encode(question)
        community_hits = self.milvus_store.search("community_summaries", vector, community_limit, ["id", "title", "summary"])
        supporting_communities = []
        for hit in community_hits:
            payload = hit["entity"]
            summary = self.community_summaries.get(payload["id"])
            if not summary:
                continue
            supporting_communities.append(
                {
                    "community_id": payload["id"],
                    "score": round(hit["distance"], 4),
                    "title": summary.title,
                    "summary": summary.summary,
                    "key_points": summary.key_points,
                }
            )
        answer = self._global_answer(question, supporting_communities)
        return SearchResult(
            mode="global",
            question=question,
            answer=answer,
            supporting_text_units=[],
            supporting_entities=[],
            supporting_relationships=[],
            supporting_claims=[],
            supporting_communities=supporting_communities,
        )

    def _local_answer(self, question: str, text_units: list[dict], entities: list[dict], relationships: list[dict], claims: list[dict]) -> str:
        if self.llm_client:
            try:
                return self.llm_client.generate_text(
                    "You answer using only the supplied GraphRAG local context.",
                    (
                        f"Question: {question}\n"
                        f"Text units: {text_units}\n"
                        f"Entities: {entities}\n"
                        f"Relationships: {relationships}\n"
                        f"Claims: {claims}"
                    ),
                )
            except Exception:
                pass
        snippets = [item["summary"] or item["text"][:160] for item in text_units[:3]]
        names = ", ".join(item["name"] for item in entities[:5])
        return f"{' '.join(snippets)} Key entities: {names}".strip()

    def _global_answer(self, question: str, communities: list[dict]) -> str:
        if self.llm_client:
            try:
                return self.llm_client.generate_text(
                    "You perform global GraphRAG reduction across community summaries.",
                    f"Question: {question}\nCommunity summaries: {communities}",
                )
            except Exception:
                pass
        return " ".join(item["summary"] for item in communities[:3])
