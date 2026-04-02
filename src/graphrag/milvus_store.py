from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pymilvus import DataType, MilvusClient

from graphrag.io_utils import ensure_dir


class MilvusStore:
    def __init__(self, uri: str, embedding_dimensions: int) -> None:
        base_dir = ensure_dir(Path(uri).parent)
        tmp_dir = ensure_dir(base_dir / "t")
        os.environ.setdefault("TMPDIR", str(tmp_dir))
        tempfile.tempdir = str(tmp_dir)
        self.client = MilvusClient(uri=uri)
        self.embedding_dimensions = embedding_dimensions

    def reset_and_prepare(self) -> None:
        for collection_name in ("text_units", "entities", "community_summaries"):
            if self.client.has_collection(collection_name):
                self.client.drop_collection(collection_name)
        self._create_collection(
            "text_units",
            [
                ("id", DataType.VARCHAR, {"max_length": 64, "is_primary": True}),
                ("document_id", DataType.VARCHAR, {"max_length": 64}),
                ("summary", DataType.VARCHAR, {"max_length": 2048}),
                ("text", DataType.VARCHAR, {"max_length": 65535}),
                ("vector", DataType.FLOAT_VECTOR, {"dim": self.embedding_dimensions}),
            ],
        )
        self._create_collection(
            "entities",
            [
                ("id", DataType.VARCHAR, {"max_length": 64, "is_primary": True}),
                ("name", DataType.VARCHAR, {"max_length": 512}),
                ("entity_type", DataType.VARCHAR, {"max_length": 128}),
                ("description", DataType.VARCHAR, {"max_length": 4096}),
                ("vector", DataType.FLOAT_VECTOR, {"dim": self.embedding_dimensions}),
            ],
        )
        self._create_collection(
            "community_summaries",
            [
                ("id", DataType.VARCHAR, {"max_length": 64, "is_primary": True}),
                ("title", DataType.VARCHAR, {"max_length": 512}),
                ("summary", DataType.VARCHAR, {"max_length": 8192}),
                ("vector", DataType.FLOAT_VECTOR, {"dim": self.embedding_dimensions}),
            ],
        )

    def index_text_units(self, rows: list[dict]) -> None:
        if rows:
            self.client.insert("text_units", rows)

    def index_entities(self, rows: list[dict]) -> None:
        if rows:
            self.client.insert("entities", rows)

    def index_community_summaries(self, rows: list[dict]) -> None:
        if rows:
            self.client.insert("community_summaries", rows)

    def search(self, collection_name: str, vector: list[float], limit: int, output_fields: list[str]) -> list[dict]:
        result = self.client.search(
            collection_name=collection_name,
            data=[vector],
            limit=limit,
            output_fields=output_fields,
        )
        return result[0] if result else []

    def close(self) -> None:
        self.client.close()

    def _create_collection(self, name: str, fields: list[tuple[str, DataType, dict]]) -> None:
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        for field_name, datatype, kwargs in fields:
            schema.add_field(field_name=field_name, datatype=datatype, **kwargs)
        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="vector", metric_type="COSINE", index_type="AUTOINDEX")
        self.client.create_collection(collection_name=name, schema=schema, index_params=index_params)
