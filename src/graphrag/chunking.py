from __future__ import annotations

from graphrag.schemas import SourceDocument, TextUnit


class TextUnitBuilder:
    def __init__(self, chunk_size: int = 180, chunk_overlap: int = 30) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build(self, document: SourceDocument) -> list[TextUnit]:
        words = document.text.split()
        units: list[TextUnit] = []
        start = 0
        order = 0
        while start < len(words):
            end = min(len(words), start + self.chunk_size)
            text = " ".join(words[start:end])
            units.append(
                TextUnit(
                    text_unit_id=f"{document.document_id}-tu-{order}",
                    document_id=document.document_id,
                    order=order,
                    text=text,
                    summary="",
                    start_word=start,
                    end_word=end,
                )
            )
            if end == len(words):
                break
            start = end - self.chunk_overlap
            order += 1
        return units
