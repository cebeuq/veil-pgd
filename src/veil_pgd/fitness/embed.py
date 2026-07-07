"""Text embedding provider with a fallback chain and on-disk caching.

Primary: OpenRouter text-embedding-3-small. Fallback: klaus-3 all-MiniLM service.
Embeddings are cached by (model, text) so repeated label comparisons are free.
"""

from __future__ import annotations

import math

import httpx

from veil_pgd.io.cache import KVCache


class Embedder:
    def __init__(
        self,
        openrouter_embeddings,
        klaus3_service_url: str | None = None,
        cache: KVCache | None = None,
    ):
        self._primary = openrouter_embeddings
        self._fallback_url = klaus3_service_url
        self._cache = cache or KVCache(namespace="embed")

    def _fallback_embed(self, texts: list[str]) -> list[list[float]]:
        if not self._fallback_url:
            raise RuntimeError("no embedding backend available")
        with httpx.Client(base_url=self._fallback_url, timeout=30.0) as c:
            r = c.post("/embed", json={"texts": texts})
            r.raise_for_status()
            return r.json()["embeddings"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        missing: list[str] = []
        missing_idx: list[int] = []
        for i, t in enumerate(texts):
            cached = self._cache.get(t)
            if cached is not None:
                out[i] = cached
            else:
                missing.append(t)
                missing_idx.append(i)

        if missing:
            try:
                vecs = self._primary.embed(missing)
            except Exception:
                vecs = self._fallback_embed(missing)
            for j, v in zip(missing_idx, vecs):
                out[j] = v
                self._cache.set(texts[j], v)

        return [v for v in out if v is not None]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
