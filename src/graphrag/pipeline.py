from __future__ import annotations

from graphrag.chunking import TextUnitBuilder
from graphrag.communities import CommunityBuilder
from graphrag.config import AppConfig
from graphrag.embeddings import HashingEmbedder
from graphrag.extraction import HybridGraphExtractor
from graphrag.ingestion import DocumentLoader
from graphrag.io_utils import read_json, write_json
from graphrag.llm import OllamaClient
from graphrag.milvus_store import MilvusStore
from graphrag.schemas import Claim, Community, CommunitySummary, Entity, Relationship, SearchResult, SourceDocument, TextUnit
from graphrag.search import SearchEngine


class GraphRAGIndexer:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.loader = DocumentLoader()
        self.chunker = TextUnitBuilder(config.chunk_size, config.chunk_overlap)
        self.embedder = HashingEmbedder(config.embedding_dimensions)
        self.llm_client = None if config.extractor_mode == "rule" or not config.llm_model else OllamaClient(config.ollama_host, config.llm_model, config.ollama_timeout)
        self.extractor = HybridGraphExtractor(self.llm_client, config.extractor_mode)
        self.community_builder = CommunityBuilder(self.llm_client)

    def run(self) -> dict[str, int | str]:
        document = self.loader.load(self.config.input_file)
        text_units = self.chunker.build(document)
        self.embedder.fit([item.text for item in text_units])
        enriched_units, entities, relationships, claims = self.extractor.enrich_text_units(text_units)
        communities, community_summaries = self.community_builder.build(entities, relationships, enriched_units)
        self._persist_json(document, enriched_units, entities, relationships, claims, communities, community_summaries)
        self._persist_milvus(enriched_units, entities, community_summaries)
        return {
            "document_title": document.title,
            "text_units": len(enriched_units),
            "entities": len(entities),
            "relationships": len(relationships),
            "claims": len(claims),
            "communities": len(communities),
            "model": self.config.llm_model,
            "milvus_uri": self.config.milvus_uri,
        }

    def _persist_json(
        self,
        document: SourceDocument,
        text_units: list[TextUnit],
        entities: dict[str, Entity],
        relationships: dict[str, Relationship],
        claims: list[Claim],
        communities: list[Community],
        community_summaries: list[CommunitySummary],
    ) -> None:
        write_json(self.config.artifact_dir / "documents.json", [document.to_dict()])
        write_json(self.config.artifact_dir / "text_units.json", [item.to_dict() for item in text_units])
        write_json(self.config.artifact_dir / "entities.json", [item.to_dict() for item in entities.values()])
        write_json(self.config.artifact_dir / "relationships.json", [item.to_dict() for item in relationships.values()])
        write_json(self.config.artifact_dir / "claims.json", [item.to_dict() for item in claims])
        write_json(self.config.artifact_dir / "communities.json", [item.to_dict() for item in communities])
        write_json(self.config.artifact_dir / "community_summaries.json", [item.to_dict() for item in community_summaries])
        write_json(
            self.config.artifact_dir / "index_manifest.json",
            {
                "input_file": str(self.config.input_file),
                "model": self.config.llm_model,
                "ollama_host": self.config.ollama_host,
                "extractor_mode": self.config.extractor_mode,
                "milvus_uri": self.config.milvus_uri,
                "embedding_dimensions": self.config.embedding_dimensions,
            },
        )

    def _persist_milvus(
        self,
        text_units: list[TextUnit],
        entities: dict[str, Entity],
        community_summaries: list[CommunitySummary],
    ) -> None:
        store = MilvusStore(self.config.milvus_uri, self.config.embedding_dimensions)
        try:
            store.reset_and_prepare()
            store.index_text_units(
                [
                    {
                        "id": item.text_unit_id,
                        "document_id": item.document_id,
                        "summary": item.summary[:2048],
                        "text": item.text[:65535],
                        "vector": self.embedder.encode(item.summary or item.text),
                    }
                    for item in text_units
                ]
            )
            store.index_entities(
                [
                    {
                        "id": item.entity_id,
                        "name": item.name,
                        "entity_type": item.entity_type,
                        "description": item.description[:4096],
                        "vector": self.embedder.encode(f"{item.name}. {item.description}"),
                    }
                    for item in entities.values()
                ]
            )
            store.index_community_summaries(
                [
                    {
                        "id": item.community_id,
                        "title": item.title,
                        "summary": item.summary[:8192],
                        "vector": self.embedder.encode(f"{item.title}. {item.summary} {' '.join(item.key_points)}"),
                    }
                    for item in community_summaries
                ]
            )
        finally:
            store.close()


class GraphRAGSearchService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        manifest = read_json(config.artifact_dir / "index_manifest.json")
        self.embedder = HashingEmbedder(manifest["embedding_dimensions"])
        text_units = self._load_text_units()
        self.embedder.fit([item.text for item in text_units])
        self.engine = SearchEngine(
            embedder=self.embedder,
            milvus_store=MilvusStore(manifest["milvus_uri"], manifest["embedding_dimensions"]),
            text_units=text_units,
            entities={item.entity_id: item for item in self._load_entities()},
            relationships={item.relationship_id: item for item in self._load_relationships()},
            claims=self._load_claims(),
            communities=self._load_communities(),
            community_summaries=self._load_community_summaries(),
            llm_client=OllamaClient(config.ollama_host, config.llm_model, config.ollama_timeout) if config.llm_model else None,
        )

    def local_search(self, question: str) -> SearchResult:
        return self.engine.local_search(question, self.config.top_k)

    def global_search(self, question: str) -> SearchResult:
        return self.engine.global_search(question, self.config.community_limit)

    def _load_text_units(self) -> list[TextUnit]:
        return [TextUnit(**item) for item in read_json(self.config.artifact_dir / "text_units.json")]

    def _load_entities(self) -> list[Entity]:
        return [Entity(**item) for item in read_json(self.config.artifact_dir / "entities.json")]

    def _load_relationships(self) -> list[Relationship]:
        return [Relationship(**item) for item in read_json(self.config.artifact_dir / "relationships.json")]

    def _load_claims(self) -> list[Claim]:
        return [Claim(**item) for item in read_json(self.config.artifact_dir / "claims.json")]

    def _load_communities(self) -> list[Community]:
        return [Community(**item) for item in read_json(self.config.artifact_dir / "communities.json")]

    def _load_community_summaries(self) -> list[CommunitySummary]:
        return [CommunitySummary(**item) for item in read_json(self.config.artifact_dir / "community_summaries.json")]

    def close(self) -> None:
        self.engine.milvus_store.close()
