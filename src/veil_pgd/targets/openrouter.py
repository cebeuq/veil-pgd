"""OpenRouter adapter: black-box VLM targets + text embeddings.

Uses the OpenAI-compatible /chat/completions endpoint with a base64 image and a
strict JSON-schema label output, temperature 0, detail low. Also exposes the
/embeddings endpoint used by the primary semantic-distance scorer.
"""

from __future__ import annotations

import time

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from veil_pgd.targets.base import LabelPrompt
from veil_pgd.types import LabelResult
from veil_pgd.util.imaging import to_data_uri
from veil_pgd.util.labels import normalize_label, parse_label_json

_LABEL_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "subject_label",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "description": "main subject, 1-3 words"}
            },
            "required": ["label"],
            "additionalProperties": False,
        },
    },
}

# Approx OpenRouter list prices (USD per 1M tokens) for rough cost accounting.
# Kept intentionally conservative; real cost comes back in usage when available.
_PRICE_PER_MTOK = {
    "openai/gpt-5.5": (1.25, 10.0),
    "google/gemini-3.5-flash": (0.30, 2.50),
}


class _Retryable(Exception):
    pass


class OpenRouterTarget:
    """A single OpenRouter vision model exposed as a Target."""

    kind = "vlm"

    def __init__(self, model: str, api_key: str, base_url: str, detail: str = "low"):
        self.name = model
        self.model = model
        self.detail = detail
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60.0,
        )

    @retry(
        retry=retry_if_exception_type(_Retryable),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        reraise=True,
    )
    def _post(self, payload: dict) -> httpx.Response:
        resp = self._client.post("/chat/completions", json=payload)
        if resp.status_code in (429, 500, 502, 503):
            raise _Retryable(f"{resp.status_code}: {resp.text[:200]}")
        return resp

    def label(self, image, prompt: LabelPrompt) -> LabelResult:
        payload = {
            "model": self.model,
            "temperature": prompt.temperature,
            "messages": [
                {"role": "system", "content": prompt.system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt.user},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": to_data_uri(image),
                                "detail": self.detail,
                            },
                        },
                    ],
                },
            ],
            "response_format": _LABEL_SCHEMA,
        }
        if prompt.max_tokens is not None:
            payload["max_tokens"] = prompt.max_tokens
        t0 = time.time()
        try:
            resp = self._post(payload)
        except Exception as e:  # noqa: BLE001 - surface as failed candidate
            return LabelResult("", "", self.model, error=str(e))
        dt = time.time() - t0

        if resp.status_code >= 400:
            return LabelResult("", resp.text[:300], self.model, latency_s=dt,
                               error=f"http {resp.status_code}")
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {}) or {}
        raw = msg.get("content") or ""
        refused = bool(msg.get("refusal")) or choice.get("finish_reason") == "content_filter"
        parsed = parse_label_json(raw) or normalize_label(raw)
        return LabelResult(
            parsed_label=parsed,
            raw=raw,
            model=self.model,
            latency_s=dt,
            cost_usd=self._estimate_cost(data.get("usage")),
            refused=refused,
        )

    def _estimate_cost(self, usage: dict | None) -> float:
        if not usage:
            return 0.0
        pin, pout = _PRICE_PER_MTOK.get(self.model, (0.0, 0.0))
        ptok = usage.get("prompt_tokens", 0)
        ctok = usage.get("completion_tokens", 0)
        return (ptok * pin + ctok * pout) / 1_000_000

    def close(self) -> None:
        self._client.close()


class OpenRouterEmbeddings:
    """Text embeddings via OpenRouter (primary semantic-distance backend)."""

    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.post(
            "/embeddings", json={"model": self.model, "input": texts}
        )
        resp.raise_for_status()
        return [d["embedding"] for d in resp.json()["data"]]

    def close(self) -> None:
        self._client.close()
