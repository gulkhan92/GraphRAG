from __future__ import annotations

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

from graphrag.llm import OllamaClient
from graphrag.schemas import Community, CommunitySummary, Entity, Relationship, TextUnit


class CommunityBuilder:
    def __init__(self, llm_client: OllamaClient | None) -> None:
        self.llm_client = llm_client

    def build(
        self,
        entities: dict[str, Entity],
        relationships: dict[str, Relationship],
        text_units: list[TextUnit],
    ) -> tuple[list[Community], list[CommunitySummary]]:
        graph = nx.Graph()
        for entity_id in entities:
            graph.add_node(entity_id)
        for relationship_id, relationship in relationships.items():
            graph.add_edge(
                relationship.source_entity_id,
                relationship.target_entity_id,
                relationship_id=relationship_id,
                weight=max(relationship.weight, 1.0),
            )

        if graph.number_of_nodes() == 0:
            return [], []

        unit_lookup = {item.text_unit_id: item for item in text_units}
        communities: list[Community] = []
        summaries: list[CommunitySummary] = []
        for index, members in enumerate(greedy_modularity_communities(graph), start=1):
            entity_ids = sorted(members)
            relationship_ids = sorted(
                relationship_id
                for relationship_id, relationship in relationships.items()
                if relationship.source_entity_id in members and relationship.target_entity_id in members
            )
            community = Community(
                community_id=f"community-{index}",
                level=0,
                entity_ids=entity_ids,
                relationship_ids=relationship_ids,
            )
            communities.append(community)
            summaries.append(self._summarize(community, entities, relationships, unit_lookup))
        return communities, summaries

    def _summarize(
        self,
        community: Community,
        entities: dict[str, Entity],
        relationships: dict[str, Relationship],
        unit_lookup: dict[str, TextUnit],
    ) -> CommunitySummary:
        entity_names = [entities[entity_id].name for entity_id in community.entity_ids[:12]]
        supporting_unit_ids = sorted(
            {
                text_unit_id
                for entity_id in community.entity_ids
                for text_unit_id in entities[entity_id].text_unit_ids
            }
        )
        snippets = [
            unit_lookup[text_unit_id].summary or unit_lookup[text_unit_id].text[:160]
            for text_unit_id in supporting_unit_ids[:6]
            if text_unit_id in unit_lookup
        ]
        fallback_title = f"Community around {entity_names[0]}" if entity_names else community.community_id
        if self.llm_client:
            try:
                payload = self.llm_client.generate_json(
                    "You create GraphRAG community reports. Return strict JSON with title, summary, key_points.",
                    (
                        f"Entities: {entity_names}\n"
                        f"Relationships: {[relationships[item].description for item in community.relationship_ids[:10]]}\n"
                        f"Supporting summaries: {snippets}"
                    ),
                )
                return CommunitySummary(
                    community_id=community.community_id,
                    title=payload.get("title", fallback_title),
                    summary=payload.get("summary", " ".join(snippets[:2])),
                    key_points=payload.get("key_points", snippets[:3]),
                    text_unit_ids=supporting_unit_ids,
                )
            except Exception:
                pass
        return CommunitySummary(
            community_id=community.community_id,
            title=fallback_title,
            summary=" ".join(snippets[:3]) or fallback_title,
            key_points=snippets[:3] or [fallback_title],
            text_unit_ids=supporting_unit_ids,
        )
