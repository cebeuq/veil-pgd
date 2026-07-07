"""Builds Target instances from Settings and maps logical names to adapters.

Central routing table: change an endpoint here (or in .env) and the rest of the
package follows. Logical names:
  - surrogate VLMs: "qwen-3.5-4b", "gemma-4-4b"  -> klaus-3 llama.cpp
  - "clip"                                         -> klaus-3 vision service
  - black-box: "openai/gpt-5.5", "google/gemini-3.5-flash" -> OpenRouter
"""

from __future__ import annotations

from veil_pgd.config import Settings, get_settings
from veil_pgd.targets.clip import ClipClient
from veil_pgd.targets.llama_server import LlamaServerTarget
from veil_pgd.targets.openrouter import OpenRouterEmbeddings, OpenRouterTarget


class Registry:
    """Lazily constructs and caches Target/embedding instances."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self._cache: dict[str, object] = {}

    # --- surrogates (klaus-3) ---
    def surrogate(self, name: str) -> LlamaServerTarget:
        if name not in self._cache:
            url = {
                "qwen-3.5-4b": self.s.klaus3_qwen_base_url,
                "gemma-4-4b": self.s.klaus3_gemma4b_base_url,
                # Reuse the pre-existing gemma-4-12b server (temporary surrogate
                # for the vertical slice before the 4B models are hosted).
                "gemma-4-12b": self.s.klaus3_gemma12b_base_url,
            }[name]
            served = "gemma-4-12b-it-q4" if name == "gemma-4-12b" else name
            self._cache[name] = LlamaServerTarget(name=name, base_url=url, served_model=served)
        return self._cache[name]  # type: ignore[return-value]

    def clip(self) -> ClipClient:
        if "clip" not in self._cache:
            self._cache["clip"] = ClipClient(self.s.klaus3_vision_service_url)
        return self._cache["clip"]  # type: ignore[return-value]

    # --- black-box (OpenRouter) ---
    def blackbox(self, model: str) -> OpenRouterTarget:
        key = f"or::{model}"
        if key not in self._cache:
            self._cache[key] = OpenRouterTarget(
                model=model,
                api_key=self.s.openrouter_api_key,
                base_url=self.s.openrouter_base_url,
            )
        return self._cache[key]  # type: ignore[return-value]

    def embeddings(self) -> OpenRouterEmbeddings:
        if "emb" not in self._cache:
            self._cache["emb"] = OpenRouterEmbeddings(
                model=self.s.embedding_model,
                api_key=self.s.openrouter_api_key,
                base_url=self.s.openrouter_base_url,
            )
        return self._cache["emb"]  # type: ignore[return-value]

    def all_surrogates(self) -> list[LlamaServerTarget]:
        return [self.surrogate(n) for n in self.s.surrogate_models]

    def all_blackbox(self) -> list[OpenRouterTarget]:
        return [self.blackbox(m) for m in self.s.blackbox_target_models]

    def close(self) -> None:
        for obj in self._cache.values():
            close = getattr(obj, "close", None)
            if callable(close):
                close()
        self._cache.clear()
