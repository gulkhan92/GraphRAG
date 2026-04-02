from __future__ import annotations

from collections import defaultdict, deque

from graphrag.schemas import Edge, Entity


class KnowledgeGraph:
    def __init__(self, entities: dict[str, Entity] | None = None, edges: dict[str, Edge] | None = None) -> None:
        self.entities = entities or {}
        self.edges = edges or {}
        self.adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in self.edges.values():
            self.adjacency[edge.source].add(edge.target)
            self.adjacency[edge.target].add(edge.source)

    def neighborhood(self, seeds: list[str], hops: int = 1) -> set[str]:
        discovered = set()
        queue = deque((seed, 0) for seed in seeds if seed in self.entities)
        while queue:
            node, depth = queue.popleft()
            if node in discovered or depth > hops:
                continue
            discovered.add(node)
            for neighbor in self.adjacency.get(node, set()):
                queue.append((neighbor, depth + 1))
        return discovered

    def rank_entities(self, entities: set[str]) -> list[dict[str, str | float]]:
        ranked: list[dict[str, str | float]] = []
        max_degree = max((len(self.adjacency.get(entity, set())) for entity in self.entities), default=1)
        for entity_name in sorted(entities, key=lambda item: len(self.adjacency.get(item, set())), reverse=True):
            degree = len(self.adjacency.get(entity_name, set()))
            ranked.append(
                {
                    "entity": entity_name,
                    "degree_centrality": round(degree / max_degree, 4) if max_degree else 0.0,
                    "supporting_chunks": len(self.entities[entity_name].chunk_ids),
                }
            )
        return ranked

    def entity_chunk_overlap(self, entities: set[str]) -> dict[str, int]:
        chunk_scores: dict[str, int] = defaultdict(int)
        for entity_name in entities:
            for chunk_id in self.entities.get(entity_name, Entity(entity_name)).chunk_ids:
                chunk_scores[chunk_id] += 1
        return chunk_scores
