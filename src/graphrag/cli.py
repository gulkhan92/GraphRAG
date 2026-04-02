from __future__ import annotations

import argparse
import json

from graphrag.config import AppConfig
from graphrag.pipeline import GraphRAGIndexer, GraphRAGSearchService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GraphRAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index data.txt into GraphRAG artifacts and Milvus")
    index_parser.add_argument("--input-file", default="data.txt")
    index_parser.add_argument("--artifact-dir", default="artifacts")
    index_parser.add_argument("--chunk-size", type=int, default=180)
    index_parser.add_argument("--chunk-overlap", type=int, default=30)
    index_parser.add_argument("--embedding-dimensions", type=int, default=256)
    index_parser.add_argument("--llm-model", default="qwen3:8b")
    index_parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    index_parser.add_argument("--ollama-timeout", type=int, default=20)
    index_parser.add_argument("--extractor-mode", choices=["ollama", "hybrid", "rule"], default="hybrid")

    local_parser = subparsers.add_parser("local-search", help="Run local GraphRAG search")
    local_parser.add_argument("--artifact-dir", default="artifacts")
    local_parser.add_argument("--question", required=True)
    local_parser.add_argument("--llm-model", default="qwen3:8b")
    local_parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    local_parser.add_argument("--ollama-timeout", type=int, default=20)
    local_parser.add_argument("--top-k", type=int, default=5)

    global_parser = subparsers.add_parser("global-search", help="Run global GraphRAG search")
    global_parser.add_argument("--artifact-dir", default="artifacts")
    global_parser.add_argument("--question", required=True)
    global_parser.add_argument("--llm-model", default="qwen3:8b")
    global_parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    global_parser.add_argument("--ollama-timeout", type=int, default=20)
    global_parser.add_argument("--community-limit", type=int, default=5)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        config = AppConfig.for_indexing(
            input_file=args.input_file,
            artifact_dir=args.artifact_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_dimensions=args.embedding_dimensions,
            llm_model=args.llm_model,
            ollama_host=args.ollama_host,
            ollama_timeout=args.ollama_timeout,
            extractor_mode=args.extractor_mode,
        )
        result = GraphRAGIndexer(config).run()
        print(json.dumps({"status": "indexed", **result}, indent=2))
        return 0

    if args.command == "local-search":
        config = AppConfig.for_search(
            artifact_dir=args.artifact_dir,
            llm_model=args.llm_model,
            ollama_host=args.ollama_host,
            ollama_timeout=args.ollama_timeout,
            top_k=args.top_k,
        )
        service = GraphRAGSearchService(config)
        result = service.local_search(args.question)
        service.close()
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "global-search":
        config = AppConfig.for_search(
            artifact_dir=args.artifact_dir,
            llm_model=args.llm_model,
            ollama_host=args.ollama_host,
            ollama_timeout=args.ollama_timeout,
            community_limit=args.community_limit,
        )
        service = GraphRAGSearchService(config)
        result = service.global_search(args.question)
        service.close()
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2
