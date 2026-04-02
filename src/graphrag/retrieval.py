from __future__ import annotations

from graphrag.embeddings import HashingEmbedder, cosine_similarity
from graphrag.extraction import GraphExtractor
from graphrag.graph_store import KnowledgeGraph
from graphrag.schemas import Chunk, RetrievedChunk


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        chunk_vectors: dict[str, list[float]],
        graph: KnowledgeGraph,
        embedder: HashingEmbedder,
        extractor: GraphExtractor,
    ) -> None:
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.chunk_vectors = chunk_vectors
        self.graph = graph
        self.embedder = embedder
        self.extractor = extractor

    def retrieve(self, question: str, top_k: int = 5, graph_hops: int = 1) -> tuple[list[RetrievedChunk], list[dict[str, str | float]]]:
        query_vector = self.embedder.encode(question)
        query_entities = set(self.extractor.extract_entities(question))
        expanded_entities = self.graph.neighborhood(list(query_entities), hops=graph_hops)
        graph_chunk_scores = self.graph.entity_chunk_overlap(expanded_entities)

        scored_chunks: list[RetrievedChunk] = []
        for chunk_id, chunk in self.chunks.items():
            semantic_score = cosine_similarity(query_vector, self.chunk_vectors.get(chunk_id, []))
            graph_score = graph_chunk_scores.get(chunk_id, 0)
            total_score = (0.75 * semantic_score) + (0.25 * graph_score)
            scored_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    score=round(total_score, 4),
                    text=chunk.text,
                )
            )

        ranked_chunks = sorted(scored_chunks, key=lambda item: item.score, reverse=True)[:top_k]
        graph_context = self.graph.rank_entities(expanded_entities)
        return ranked_chunks, graph_context
