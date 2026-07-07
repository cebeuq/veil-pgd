"""Rank decoy candidates by CLIP image-text similarity (reachability).

A decoy is only useful if the VLM can actually be pushed to output it. CLIP
image-text cosine to the (rendered or clean) image is a cheap reachability
predictor: higher similarity => more reachable.
"""

from __future__ import annotations

from PIL import Image

from veil_pgd.targets.clip import ClipClient


def rank_by_reachability(
    clip: ClipClient, image: Image.Image, candidates: list[str]
) -> list[tuple[str, float]]:
    if not candidates:
        return []
    sims = clip.image_text_similarity(image, candidates)
    return sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
