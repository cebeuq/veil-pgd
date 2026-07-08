# v0.2.1 findings — recover attack strength + cross-arch judges + Tier-1 gate

GPU host (RTX PRO 6000, 96GB). Same 60 Imagenette images, ε=6/255, 120 steps, subset 6,
grad-norm, max_per_family 2, min_feature 1, M4 feature-tower steering ON. JPEG q85 at eval.

## What changed vs v0.2.0
v0.2.0 regressed on the frontier because it moved DINOv2 + InternViT **out** of the attack to
use them as held-out. v0.2.1 fixes this two ways:
1. **Attack = full v0.1 ensemble again** (13 towers: 8 contrastive + AIMv2 + DINOv2 + MoonViT +
   InternViT + MiniMax-M3). Recovers v0.1 strength.
2. **Held-out = separate never-attacked cross-arch JUDGES**, so measurement no longer
   cannibalizes the attack: DFN-H14, DFN-L14, **C-RADIOv3-H** (agglomerative CLIP+SigLIP2+
   DINOv2+SAM distillation) and **Qwen3-VL-8B vision** (a real frontier VLM captioner tower).
   Both new judges were probed differentiable on the GPU host (see `tier1_probe_findings.md`).

## Frontier flip rate — fixed metric (M5), flip over CLEAN-CORRECT trials
TAU_CORRECT=0.40 TAU_WRONG=0.50 TAU_MOVE=0.40. n_correct: gpt=29, gemini=38, BOTH=67.

Numbers below use a **24-token output cap** on the frontier judges (original run).

| config | gpt-5.5 | gemini-3.5-flash | BOTH | 95% CI (BOTH) |
|---|---|---|---|---|
| v0.1 (repro) | 20.7% | 44.7% | 34.3% | [23.0, 45.9] |
| v0.2.0 | 6.9% | 50.0% | 31.3% | [20.3, 42.9] |
| **v0.2.1 base (13-tower)** | **20.7%** | **52.6%** | **38.8%** | [27.3, 50.7] |
| v0.2.1 + Tier-1 giants (15-tower) | 17.2% | 50.0% | 35.8% | [24.6, 47.7] |

**v0.2.1 base is the new best.** It restores gpt-5.5 to the v0.1 level (20.7%, up from
v0.2.0's 6.9%) and pushes gemini to its highest (52.6%), for the best pooled BOTH rate
(38.8% vs v0.1 34.3% / v0.2.0 31.3%). CIs overlap at n=60, but base dominates on every
column and the gpt regression is clearly repaired.

### Correction: uncapped GPT-5.5 output (adopted headline)
GPT-5.5 is a reasoning model, and the 24-token cap sometimes truncated it before it emitted
a visible `{"label": ...}` (finish_reason=length, refusal=None, content=None), which scored as
an empty answer, not a refusal. Those empty trials sat in the clean-correct denominator but
could never flip, deflating GPT's rate. Removing the output cap (`max_tokens` unset) and
re-querying GPT-5.5 on runs/v021_base (Gemini cache untouched) eliminated all empties
(0/60 clean, 0/60 adv) and raised the true rate:

| config (uncapped GPT) | gpt-5.5 | gemini-3.5-flash | BOTH |
|---|---|---|---|
| **v0.2.1 base, ε=6 plain** | **37.1%** [21.4, 53.3] (n=35) | 52.6% [36.7, 68.4] (n=38) | **45.2%** [33.8, 56.6] (n=73) |
| v0.2.1 perceptual, ε=6 | 25.7% [11.8, 41.2] (n=35) | 44.7% [28.9, 60.6] (n=38) | 35.6% [24.7, 46.8] (n=73) |

These uncapped numbers are the ones reported in the README/model card. The cap change is now
the default in `LabelPrompt` (`max_tokens=None`).

## Held-out (cross-arch encoder-margin, JPEG) — bootstrap 95% CI
| config | train flip | held-out flip | ssim | lpips |
|---|---|---|---|---|
| v0.2.1 base | 67.3% [60.0, 74.1] | 28.5% [21.1, 36.1] | 0.939 | 0.134 |
| v0.2.1 +giants | 64.3% [56.2, 71.8] | 27.2% [20.0, 34.5] | 0.939 | 0.133 |

Paired (giants − base, same 60 images): train Δ = −3.1pp [−6.0, −0.5] *significant*;
held-out Δ = −1.3pp [−5.3, +2.6].

## Gate decision: REJECT the Tier-1 contrastive giants
Adding SigLIP2-giant + MetaCLIP2-H-worldwide to the attack **hurt** on every axis: frontier
BOTH −3.0pp, gpt −3.5pp, gemini −2.6pp; train margin significantly worse; held-out flat-to-down.
Diluting the per-step subset with two more near-CLIP giants (under max_per_family=2) traded
away steps that were previously spent on the architecturally diverse feature towers. They add
~7.6 GB VRAM and ~15% wall-clock for negative return, so they are not adopted.

**Adopted v0.2.1 = base config** (full 13-tower v0.1 attack + cross-arch Qwen3-VL & C-RADIO
judges + M4). The two new judges are kept purely as measurement (zero attack cost) and give,
for the first time, a transfer number against a real VLM captioner tower.
