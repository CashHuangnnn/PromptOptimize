"""
Lightweight HTTP client for BGE-M3 embeddings (OpenAI-compatible /v1/embeddings).
"""
from __future__ import annotations

import json
import logging
import math
import time
import urllib.request
from typing import List, Optional

logger = logging.getLogger(__name__)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return dot / (norm_a * norm_b)


class BGEClient:
    """
    Sends texts to a running BGE-M3 server (vLLM / TEI) and returns
    float embeddings.

    Example
    -------
    client = BGEClient("http://localhost:10013/v1", "bge-m3")
    emb = client.embed("What is the capital of France?")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:10013/v1",
        model_name: str = "bge-m3",
        api_key: str = "EMPTY",
        timeout: int = 60,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _request(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.base_url}/embeddings"
        payload = json.dumps(
            {"model": self.model_name, "input": texts}
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(url, data=payload, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    # Sort by index to preserve order
                    items = sorted(body["data"], key=lambda x: x["index"])
                    return [item["embedding"] for item in items]
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    logger.warning(
                        "BGE request failed (attempt %d/%d): %s",
                        attempt + 1, self.max_retries, exc,
                    )
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise RuntimeError(
                        f"BGE embedding request failed after {self.max_retries} attempts"
                    ) from exc
        return []  # unreachable

    def embed(self, text: str) -> List[float]:
        """Return the embedding for a single string."""
        return self._request([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Return embeddings for a list of strings."""
        if not texts:
            return []
        return self._request(texts)

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        return _cosine_similarity(a, b)
