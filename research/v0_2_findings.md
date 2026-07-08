# v0.2.0 findings — n=60, cross-architecture held-out, M4 ablation (2026-07-07)

Infra: GPU host (RTX PRO 6000 Blackwell, 96GB, CUDA 13). 60 Imagenette images (6/class,
disjoint from the 240-image exemplar pool used for M4 centroids). 120 PGD steps, eps=6/255,
subset=6, grad_norm ON, max_per_family=2, min_feature=1. Within-Imagenette reciprocal decoys.
Flip = decoy beats truth after JPEG Q85 (per-encoder margin crosses 0). Rates are pooled over
encoders with image-level bootstrap 95% CIs (10k resamples).

## Encoder split (M1 — now genuinely cross-architecture)
- TRAIN (11): 8 contrastive (CLIP/EVA/SigLIP2/MetaCLIP/ConvNeXt) + aimv2 (SSL) + moonvit + minimax-m3 (VLM towers).
- HELD-OUT (5): dfn-H14-378, dfn-L14, siglip2-so400m-378 (CLIP-family anchors) + **dinov2-L-reg (SSL, family not in train)** + **internvit-300m-v2_5 (VLM tower, not in train)**.
  Held-out now contains architecture families the train set never sees, so held-out flips = real cross-architecture transfer (scored via M4 centroids for the feature towers).

## Results (open-encoder margin flips; frontier VLM eval separate)
| cell | train flip | held-out (cross-arch) flip | SSIM | LPIPS | PSNR |
|------|-----------|-----------------------------|------|-------|------|
| v02_e6_plain (M4 ON)  | 74.1% [68.3, 79.2] | 24.7% [18.3, 31.3] | 0.939 | 0.135 | 33.7 |
| v02_e6_noM4 (M4 OFF)  | 65.3% [59.4, 70.8] | 20.7% [15.0, 26.7] | 0.939 | 0.136 | 33.8 |
| v02_e6_perc (M4 ON + LPIPS/DCT) | 60.2% [52.6, 67.3] | 14.3% [9.3, 20.0] | **0.961** | **0.023** | **35.7** |

## M4 ablation (paired bootstrap, same 60 images)
- **train:   Δ = +8.8pp, 95% CI [+5.8, +12.1]  — significant (CI excludes 0)**
- **held-out: Δ = +4.0pp, 95% CI [+1.3, +7.0]  — significant (CI excludes 0)**

Conclusion: giving feature-only towers an image-feature decoy/truth centroid target (instead of
untargeted repel) significantly improves both in-ensemble and cross-architecture transfer at
identical stealth (SSIM/LPIPS/PSNR essentially unchanged). M4 stays ON by default.

## Frontier VLM transfer (n=60, fixed metric M5, bootstrap 95% CI)
Held-out frontier judges gpt-5.5 + gemini-3.5-flash, post-JPEG Q85. Fixed flip rule:
clean non-empty AND adv non-empty AND clean-correct (dist<0.40 to truth) AND adv-wrong
(dist>=0.50 to truth) AND adv moved off the clean label (dist>=0.40). Rate = flips over
CLEAN-CORRECT trials only (per model). Raw labels saved to each run's frontier_raw.json
so thresholds can be re-scored offline (--rescore) without new API calls.

| cell | gpt-5.5 | gemini-3.5-flash | pooled |
|------|---------|------------------|--------|
| v02_e6_plain (our attack) | 6.9% [0, 17] (n=29) | 50.0% [34, 66] (n=38) | **31.3% [20, 43]** (n=67) |
| noise SSIM-matched | 0.0% | 2.6% | 1.5% [0, 4.9] |
| noise uniform eps6 | 0.0% | 2.6% | 1.5% [0, 4.9] |

**Attack vs noise is significant** — pooled CI [20, 43] vs [0, 4.9] do not overlap. The
structured perturbation beats matched-budget random noise against real frontier VLMs.

Caveats:
- Strong model split: Gemini 50% vs GPT-5.5 6.9%. GPT-5.5 is much more robust; when fooled
  it tends to EMPTY/refuse rather than emit a confident wrong label, which the metric
  conservatively does NOT count as a flip. Pooled rate is carried by Gemini.
- Unequal denominators (gpt n_correct=29, gemini=38 of 60): gpt-5.5's clean labels more
  often fall outside the 0.40 "correct" band (verbose/scene labels like "man fishing"),
  a labeling-style effect that caveats direct model-to-model rate comparison.

## CONTROLLED v0.1-vs-v0.2 comparison (same 60 imgs, same fixed metric, same cached clean labels)
Ran the v0.1 recipe on testset60: `--train full --decoys v0.1` (full ensemble incl.
DINOv2+InternViT IN training, jellyfish-style cross-domain decoys, no M4). Frontier-scored
with the identical fixed metric + the SAME cached clean labels as v0.2. Only the recipe differs.

| recipe | gpt-5.5 | gemini | pooled |
|--------|---------|--------|--------|
| v0.1 (v01repro_e6_plain) | 20.7% [7, 37] | 44.7% [29, 61] | **34.3% [23, 46]** |
| v0.2 (v02_e6_plain)      |  6.9% [0, 17] | 50.0% [34, 66] |  31.3% [20, 43] |

**VERDICT: v0.2 did NOT beat v0.1.** Pooled is a statistical tie (CIs overlap heavily),
but on the HARD target gpt-5.5 v0.1 is materially stronger (20.7% vs 6.9%). v0.2 only edges
the easy target (gemini).

Root cause (3 confounded changes in the v0.2 recipe, at least one harmful):
1. **Smaller attack ensemble** — v0.2 moved DINOv2+InternViT OUT of training to form the
   cross-arch held-out, so it attacked with 11 encoders vs v0.1's 13. Fewer attackers =
   weaker attack, worst on the robust gpt-5.5. THIS is the likely main cause.
2. Decoys — v0.1 jellyfish cross-domain vs v0.2 within-Imagenette reciprocal (less distinctive direction).
3. M4 (v0.2-only) helped internally (+8.8/+4.0pp ablation) but didn't recover the gap.

**Fix (next):** keep the FULL ensemble in the attack (v0.1 strength) + add SEPARATE
never-trained encoders as held-out judges (v0.2 measurement integrity) + keep M4 + fixed
metric + noise control. Do NOT sacrifice attack towers to serve as held-out.

**NOTE — no new towers yet:** this v0.2 used the SAME 17 encoders as v0.1, only re-split.
None of the researched Tier-1 candidates (SigLIP2-giant, MetaCLIP-2-giant, Qwen3-VL vision,
C-RADIOv3-H) have been added — those are v0.2.1 (Tier 1), still pending.

## Notes / caveats
- These are open-encoder flips (our train + held-out towers), NOT frontier VLM (gpt-5.5/gemini)
  flips. Frontier eval on n=60 with the fixed flip metric (M5) is the next step; the open held-out
  is a free, high-signal cross-architecture proxy.
- Perceptual cell reaches genuine imperceptibility (SSIM 0.961 / LPIPS 0.023) at reduced transfer —
  same Pareto shape as v0.1 but now measured on a cross-architecture held-out with CIs.
- n=60 CIs are tight enough to rank cells; the M4 effect is the first result here with a
  significance claim rather than a point estimate.
