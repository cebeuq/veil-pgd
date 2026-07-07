"""End-to-end orchestrator: image + truth -> protected image + manifest.

Flow: decoy pool -> Tier A surrogate search -> stealth gate (inside Tier A) ->
Tier B black-box validation -> pick best -> write artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from veil_pgd.config import Settings, get_settings
from veil_pgd.decoy import build_decoy_pool
from veil_pgd.fitness.embed import Embedder
from veil_pgd.io.artifacts import save_result
from veil_pgd.optimizer.tier_a import TierA
from veil_pgd.optimizer.tier_b import TierB
from veil_pgd.targets.registry import Registry
from veil_pgd.util.klaus3 import make_lpips_fn
from veil_pgd.util.labels import normalize_label


@dataclass
class ProtectResult:
    manifest: dict
    protected: Image.Image


def protect_image(
    image_path: str,
    truth: str,
    settings: Settings | None = None,
    skip_blackbox: bool = False,
    stealth_thresholds=None,
    reg: Registry | None = None,
) -> ProtectResult:
    s = settings or get_settings()
    truth = normalize_label(truth)
    image = Image.open(image_path).convert("RGB")

    owns_reg = reg is None
    reg = reg or Registry(s)
    try:
        embedder = Embedder(reg.embeddings(), s.klaus3_vision_service_url)
        clip = reg.clip()
        surrogates = reg.all_surrogates()
        lpips_fn = make_lpips_fn(s.klaus3_vision_service_url)

        primary_surrogate = surrogates[0]
        decoys = build_decoy_pool(
            image, truth, primary_surrogate, clip, embedder,
            shortlist_size=s.optimizer.decoy_shortlist_size,
        )

        tier_a = TierA(
            s, surrogates, clip, embedder, lpips_fn=lpips_fn,
            stealth_thresholds=stealth_thresholds,
        )
        try:
            top_k = tier_a.search(image, truth, decoys)
        finally:
            tier_a.close()

        if not top_k:
            raise RuntimeError(
                "No stealth-gated candidate found. Loosen thresholds or check services."
            )

        if not skip_blackbox:
            tier_b = TierB(s, reg.all_blackbox(), embedder)
            top_k = tier_b.validate(image, truth, top_k)
            best = max(top_k, key=lambda c: c.blackbox_fitness)
        else:
            best = max(top_k, key=lambda c: c.surrogate_fitness)

        from veil_pgd.render import render

        protected = render(image, best.spec)
        manifest = save_result(image_path, protected, best, truth)
        return ProtectResult(manifest=manifest, protected=protected)
    finally:
        if owns_reg:
            reg.close()
