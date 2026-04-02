from __future__ import annotations

import unittest

from graphrag.chunking import TextUnitBuilder
from graphrag.schemas import SourceDocument


class TextChunkerTests(unittest.TestCase):
    def test_chunker_preserves_overlap(self) -> None:
        words = " ".join(f"word{i}" for i in range(10))
        document = SourceDocument(document_id="doc1", title="doc", path="doc.txt", text=words)

        chunks = TextUnitBuilder(chunk_size=4, chunk_overlap=1).build(document)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].text, "word0 word1 word2 word3")
        self.assertEqual(chunks[1].text, "word3 word4 word5 word6")


if __name__ == "__main__":
    unittest.main()
