from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from graphrag.config import AppConfig
from graphrag.pipeline import GraphRAGIndexer, GraphRAGSearchService


class PipelineTests(unittest.TestCase):
    def test_index_and_search_round_trip(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as temp_dir:
            root = Path(temp_dir)
            input_file = root / "data.txt"
            artifact_dir = root / "a"
            input_file.write_text(
                (
                    "Leonardo da Vinci studied art in Florence. "
                    "Leonardo worked with Verrocchio and later served the Duke of Milan. "
                    "His notebooks discuss engineering, anatomy, and painting."
                ),
                encoding="utf-8",
            )

            index_config = AppConfig.for_indexing(
                input_file=input_file,
                artifact_dir=artifact_dir,
                chunk_size=18,
                chunk_overlap=3,
                extractor_mode="rule",
                llm_model="",
            )
            summary = GraphRAGIndexer(index_config).run()
            self.assertEqual(summary["document_title"], "data")
            self.assertGreaterEqual(summary["entities"], 2)

            search_config = AppConfig.for_search(artifact_dir=artifact_dir, top_k=3, community_limit=3, llm_model="")
            local_result = GraphRAGSearchService(search_config).local_search("What did Leonardo study?")
            global_result = GraphRAGSearchService(search_config).global_search("What themes appear in the book?")

            self.assertEqual(local_result.mode, "local")
            self.assertTrue(local_result.supporting_text_units)
            self.assertEqual(global_result.mode, "global")
            self.assertTrue(global_result.supporting_communities)
            self.assertTrue((artifact_dir / "community_summaries.json").exists())


if __name__ == "__main__":
    unittest.main()
