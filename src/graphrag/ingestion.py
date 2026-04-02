from __future__ import annotations

import hashlib
from pathlib import Path

from graphrag.schemas import SourceDocument


class DocumentLoader:
    def load(self, input_file: Path) -> SourceDocument:
        text = self._clean_text(input_file.read_text(encoding="utf-8")).strip()
        if not text:
            raise ValueError(f"No text found in {input_file}")
        document_id = hashlib.md5(str(input_file).encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
        return SourceDocument(
            document_id=document_id,
            title=input_file.stem,
            path=str(input_file),
            text=text,
        )

    @staticmethod
    def _clean_text(text: str) -> str:
        start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
        end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
        if start_marker in text:
            text = text.split(start_marker, 1)[1]
        if end_marker in text:
            text = text.split(end_marker, 1)[0]
        return text.strip()
