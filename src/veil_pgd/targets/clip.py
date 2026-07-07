"""Thin HTTP client to the klaus-3 CLIP service.

CLIP does double duty:
  1. As a *target* (zero-shot classify over a candidate label set).
  2. As a *surrogate fitness / reachability* signal (text-image cosine).

All torch/open_clip inference happens on klaus-3; this is just a client so the
Mac stays torch-free.
"""

from __future__ import annotations

import time

import httpx

from veil_pgd.targets.base import LabelPrompt
from veil_pgd.types import LabelResult
from veil_pgd.util.imaging import to_png_bytes
from veil_pgd.util.labels import normalize_label


class ClipClient:
    """Client for the klaus-3 vision service CLIP endpoints."""

    kind = "clip"
    name = "clip"

    def __init__(self, service_url: str):
        self._client = httpx.Client(base_url=service_url, timeout=60.0)

    def zero_shot(self, image, labels: list[str]) -> list[tuple[str, float]]:
        """Return (label, prob) pairs sorted descending."""
        files = {"image": ("img.png", to_png_bytes(image), "image/png")}
        resp = self._client.post("/clip/zero_shot", files=files,
                                 data={"labels": "\n".join(labels)})
        resp.raise_for_status()
        scores = resp.json()["scores"]  # {label: prob}
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def image_text_similarity(self, image, texts: list[str]) -> dict[str, float]:
        """Cosine similarity between the image and each text (reachability)."""
        files = {"image": ("img.png", to_png_bytes(image), "image/png")}
        resp = self._client.post("/clip/similarity", files=files,
                                 data={"texts": "\n".join(texts)})
        resp.raise_for_status()
        return resp.json()["similarity"]

    def label(self, image, prompt: LabelPrompt) -> LabelResult:
        """Target interface: needs a candidate label set passed via notes.

        For the generic Target protocol we can't classify without candidates, so
        callers that want CLIP-as-target should use `zero_shot` directly. This
        method exists for protocol conformance and returns the top ImageNet-ish
        guess if the service exposes an open vocabulary endpoint.
        """
        t0 = time.time()
        files = {"image": ("img.png", to_png_bytes(image), "image/png")}
        resp = self._client.post("/clip/caption", files=files)
        dt = time.time() - t0
        if resp.status_code >= 400:
            return LabelResult("", resp.text[:200], self.name, latency_s=dt,
                               error=f"http {resp.status_code}")
        raw = resp.json().get("label", "")
        return LabelResult(normalize_label(raw), raw, self.name, latency_s=dt)

    def close(self) -> None:
        self._client.close()
