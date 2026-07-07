"""Helpers for talking to the klaus-3 vision service (LPIPS delegate)."""

from __future__ import annotations

import httpx
from PIL import Image

from veil_pgd.util.imaging import to_png_bytes


def make_lpips_fn(service_url: str | None):
    """Return a callable (orig, mod) -> lpips float, or None if unavailable.

    LPIPS needs torch, which lives on klaus-3. We probe the service lazily; if it
    is unreachable the gate simply skips LPIPS (degrades gracefully).
    """
    if not service_url:
        return None

    client = httpx.Client(base_url=service_url, timeout=30.0)

    def lpips_fn(orig: Image.Image, mod: Image.Image) -> float:
        files = {
            "a": ("a.png", to_png_bytes(orig), "image/png"),
            "b": ("b.png", to_png_bytes(mod.resize(orig.size)), "image/png"),
        }
        r = client.post("/lpips", files=files)
        r.raise_for_status()
        return float(r.json()["lpips"])

    return lpips_fn
