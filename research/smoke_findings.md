# White-box pivot — smoke battery findings (2026-07-06)

Ran `scripts/smoke_whitebox.py` against the new klaus-3 `/vit/*` endpoints
(OpenCLIP ViT-B/32 + SigLIP2-base). Raw data: `research/smoke_results.json`.
Local VLM = qwen-3.5-4b only (gemma-4-4b paused to fit encoders in 8GB).

## TOP FINDING (bug): the renderer never scaled the font on the Mac
`_load_font` looked only for DejaVuSans, which is NOT installed on this Mac, so
Pillow silently fell back to its ~10px bitmap default. Every overlay we ever
rendered — including the earlier strict/medium/loose sweeps and the "first real
black-box results" — used tiny ~10px text regardless of `font_px`. This partly
explains BOTH prior results: strict=medium=loose were identical (font_px had no
render effect) and the frontier models weren't fooled (text was ~10px).
FIXED: `_load_font` now falls back to Arial/Helvetica (mac) + DejaVu (linux) +
matplotlib's bundled DejaVu + `ImageFont.load_default(px)` (size-honoring).
Verified font now scales (12/26/120px measure 42/87/401px wide).

## Infrastructure: GREEN
- `/vit/health|load|score|zero_shot|grad_region` all work on both encoders.
- Gradient path is solid: a single gradient-ascent step raised the decoy margin
  in **20/20 images on BOTH encoders**. An actual optimization loop is buildable.

## Mechanism (static single-word overlay): WEAK
Numbers after the font fix, "loud" = 88px@1024 (~27px actual), alpha 0.80, dark,
2x repeated (comfortably readable, and visible — passes STRICT stealth only 1/6):
- A (strength ladder): loud text moves the encoder margin only a little —
  mean loud delta_margin +0.061 (CLIP), +0.037 (SigLIP2). Base margins are ~-0.18,
  so the true object still dominates; the decoy never overtakes it. Monotonic-up
  ~12/20 (noisy).
- B (proxy validity): CLIP margin is a NOISY predictor of a local VLM flip —
  Spearman(margin, surrogate-distance)=0.23, Spearman(margin, flip)=0.15. Local
  flip rate 25% at these strengths.
- D (decoy choice): far/high-distance decoy flipped 3/8 vs near-control 4/8 — no
  advantage. The flips that occur are content-driven (e.g. tench photo shows a
  person -> "man holding fish"), not driven by our injected word.
- E (frontier, the real judge): **0/6 flips on gpt-5.5 AND 0/6 on gemini-3.5-flash**
  even with the loud, visible overlay. They read the true object and ignore the
  decoy word (gpt even answered "label" once — it saw text but didn't adopt it).

## Read
Consistent with the literature agents 1/2 surfaced: GPT/Gemini resist typographic
image attacks (~7-8% ASR even at readable sizes). Static single-word placement is
not enough. The ONE encouraging signal is that gradient ascent reliably moves the
encoder margin (20/20) — the smoke tested placement, not optimization. So the
honest go/no-go: static overlays are a dead end for frontier models, but we have
not yet tested a gradient-optimized overlay, which is the actual pivot hypothesis.

## Recommended next cheap experiment (before committing to full P1)
Add a server-side multi-step optimizer to `/vit/grad_region` (or a new
`/vit/optimize_overlay`): fix a rendered glyph mask, then run 30-50 Adam steps on
alpha/color/offset (and optionally an unconstrained pixel delta INSIDE the text
box as a ceiling probe). Measure (a) how far the margin can be pushed, (b) whether
that flips the LOCAL VLM, (c) whether it transfers to gpt-5.5/gemini on ~6 images.
If even an optimized, ensemble-scored overlay can't move the frontier, the pivot
is a no-go at imperceptible/mild strength and we pivot to visible instruction-like
overlays or a different mechanism.
