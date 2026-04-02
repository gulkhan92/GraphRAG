from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    input_file: Path
    artifact_dir: Path
    milvus_uri: str
    chunk_size: int = 180
    chunk_overlap: int = 30
    embedding_dimensions: int = 256
    llm_model: str = "qwen3:8b"
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_timeout: int = 20
    extractor_mode: str = "hybrid"
    top_k: int = 5
    community_limit: int = 5

    @classmethod
    def for_indexing(
        cls,
        input_file: str | Path = "data.txt",
        artifact_dir: str | Path = "artifacts",
        chunk_size: int = 180,
        chunk_overlap: int = 30,
        embedding_dimensions: int = 256,
        llm_model: str = "qwen3:8b",
        ollama_host: str = "http://127.0.0.1:11434",
        ollama_timeout: int = 20,
        extractor_mode: str = "hybrid",
    ) -> "AppConfig":
        artifact_path = Path(artifact_dir).expanduser().resolve()
        return cls(
            input_file=Path(input_file).expanduser().resolve(),
            artifact_dir=artifact_path,
            milvus_uri=str((artifact_path / "m" / "g.db").resolve()),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_dimensions=embedding_dimensions,
            llm_model=llm_model,
            ollama_host=ollama_host,
            ollama_timeout=ollama_timeout,
            extractor_mode=extractor_mode,
        )

    @classmethod
    def for_search(
        cls,
        artifact_dir: str | Path = "artifacts",
        llm_model: str = "qwen3:8b",
        ollama_host: str = "http://127.0.0.1:11434",
        ollama_timeout: int = 20,
        top_k: int = 5,
        community_limit: int = 5,
    ) -> "AppConfig":
        artifact_path = Path(artifact_dir).expanduser().resolve()
        return cls(
            input_file=artifact_path / "data.txt",
            artifact_dir=artifact_path,
            milvus_uri=str((artifact_path / "m" / "g.db").resolve()),
            llm_model=llm_model,
            ollama_host=ollama_host,
            ollama_timeout=ollama_timeout,
            top_k=top_k,
            community_limit=community_limit,
        )
