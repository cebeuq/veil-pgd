"""Adapter for klaus-3 VLM surrogates served by llama.cpp (OpenAI-compatible).

Same request surface as OpenRouter but points at a local tailnet endpoint and
does no cost accounting (free Tier A search).
"""

from __future__ import annotations

import time

import httpx

from veil_pgd.targets.base import LabelPrompt
from veil_pgd.types import LabelResult
from veil_pgd.util.imaging import to_data_uri
from veil_pgd.util.labels import normalize_label, parse_label_json


class LlamaServerTarget:
    """A single llama.cpp-served VLM on klaus-3 exposed as a Target.

    Retries transient states: a 503 "Loading model" (cold start) or a 200 with
    empty content (model warming up) is retried a few times so a mid-load call
    is not silently scored as a failed candidate during a sweep.
    """

    kind = "vlm"

    def __init__(
        self,
        name: str,
        base_url: str,
        served_model: str | None = None,
        max_retries: int = 4,
    ):
        self.name = name
        self.served_model = served_model or name
        self.max_retries = max_retries
        self._client = httpx.Client(base_url=base_url, timeout=120.0)

    def label(self, image, prompt: LabelPrompt) -> LabelResult:
        payload = {
            "model": self.served_model,
            "temperature": prompt.temperature,
            "messages": [
                {"role": "system", "content": prompt.system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt.user},
                        {"type": "image_url", "image_url": {"url": to_data_uri(image)}},
                    ],
                },
            ],
        }
        if prompt.max_tokens is not None:
            payload["max_tokens"] = prompt.max_tokens
        t0 = time.time()
        last_err = ""
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post("/chat/completions", json=payload)
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
                time.sleep(2 * (attempt + 1))
                continue
            if resp.status_code == 503:  # model still loading
                last_err = "503 loading"
                time.sleep(3 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                return LabelResult("", resp.text[:300], self.name,
                                   latency_s=time.time() - t0,
                                   error=f"http {resp.status_code}")
            data = resp.json()
            raw = ((data.get("choices") or [{}])[0].get("message", {}) or {}).get("content") or ""
            if not raw.strip():  # warming up / empty generation
                last_err = "empty content"
                time.sleep(2 * (attempt + 1))
                continue
            parsed = parse_label_json(raw) or normalize_label(raw)
            return LabelResult(parsed_label=parsed, raw=raw, model=self.name,
                               latency_s=time.time() - t0)
        return LabelResult("", "", self.name, latency_s=time.time() - t0, error=last_err)

    def close(self) -> None:
        self._client.close()
