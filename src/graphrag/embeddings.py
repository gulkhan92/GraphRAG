from __future__ import annotations

import hashlib
import math
import re
from collections import Counter


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9']+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


class HashingEmbedder:
    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        self.idf = [1.0] * dimensions

    def fit(self, texts: list[str]) -> None:
        total_docs = max(1, len(texts))
        document_frequency = [0] * self.dimensions
        for text in texts:
            seen = {self._bucket(token) for token in set(tokenize(text))}
            for bucket in seen:
                document_frequency[bucket] += 1
        self.idf = [
            math.log((1 + total_docs) / (1 + df)) + 1.0
            for df in document_frequency
        ]

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        counts = Counter(tokenize(text))
        total = sum(counts.values())
        if total == 0:
            return vector
        for token, count in counts.items():
            bucket = self._bucket(token)
            vector[bucket] += (count / total) * self.idf[bucket]
        return vector

    def _bucket(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).hexdigest()
        return int(digest, 16) % self.dimensions
