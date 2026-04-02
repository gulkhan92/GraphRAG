from __future__ import annotations

from graphrag.schemas import RetrievedChunk


class AnswerSynthesizer:
    def synthesize(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        graph_context: list[dict[str, str | float]],
    ) -> str:
        if not chunks:
            return f"No supporting context was found for: {question}"

        answer_lines = [
            f"Question: {question}",
            "Summary:",
            self._summarize_chunks(chunks),
        ]
        if graph_context:
            top_entities = ", ".join(item["entity"] for item in graph_context[:5])
            answer_lines.append(f"Relevant graph entities: {top_entities}")
        answer_lines.append("This response is generated from local retrieval artifacts without an external LLM.")
        return "\n".join(answer_lines)

    @staticmethod
    def _summarize_chunks(chunks: list[RetrievedChunk]) -> str:
        selected_sentences: list[str] = []
        for chunk in chunks[:3]:
            sentence = chunk.text.strip().split(".")[0].strip()
            if sentence:
                selected_sentences.append(sentence + ".")
        return " ".join(selected_sentences)
