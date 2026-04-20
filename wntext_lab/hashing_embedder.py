from __future__ import annotations

import hashlib
from typing import List

import numpy as np


class HashingEmbedder:
    def __init__(self, dim: int = 1024, ngram_min: int = 3, ngram_max: int = 5):
        self.dim = dim
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max

    def embed(self, text: str) -> List[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        normalized = f" {str(text).lower().strip()} "
        if not normalized.strip():
            return vector.tolist()
        for n in range(self.ngram_min, self.ngram_max + 1):
            for idx in range(max(1, len(normalized) - n + 1)):
                ngram = normalized[idx : idx + n]
                digest = hashlib.md5(ngram.encode("utf-8")).hexdigest()
                bucket = int(digest[:8], 16) % self.dim
                sign = -1.0 if int(digest[8:10], 16) % 2 else 1.0
                vector[bucket] += sign
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.tolist()

    def cosine(self, left: List[float], right: List[float]) -> float:
        lhs = np.asarray(left, dtype=np.float32)
        rhs = np.asarray(right, dtype=np.float32)
        denom = float(np.linalg.norm(lhs) * np.linalg.norm(rhs))
        if denom == 0:
            return 0.0
        return float(np.dot(lhs, rhs) / denom)
