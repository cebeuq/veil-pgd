# Ensemble EOT-PGD v1 — the pivot works

Date: 2026-07-06. Hardware: DGX Spark spark1/spark2 (GB10, 128GB unified, CUDA 13,
torch 2.12+cu130 aarch64). Test set: 40 Imagenette images (10 classes). Attack =
L∞ momentum-PGD over a rotating ensemble of vision encoders + EOT (JPEG-STE,
resize round-trip, blur, crop) in the loop. Full-image imperceptible-ish pixel
perturbation (NOT text — dropped after the optimizer probe).

## Headline

At **eps=12/255, 250 steps, subset=6** (spark2, `runs/v1_eps12`):

| group | encoders | clean margin | adv | **adv+JPEG** | decoy-beats-truth after JPEG |
|-------|----------|--------------|-----|--------------|------------------------------|
| train (in-ensemble) | 8 | −0.162 | +0.202 | **+0.195** | **320/320 (100%)** |
| held-out (unseen arch) | 4 | −0.177 | +0.031 | **+0.045** | **106/160 (66%)** |

**Frontier held-out transfer, post-JPEG** (never in the ensemble, black-box API,
20 images): **gpt-5.5 7/20 (35%), gemini-3.5-flash 8/20 (40%)** flipped to a
semantically-far label. `runs/v1_eps12/frontier_eval.json`.

Real examples (clean → adv, post-JPEG): golf ball → "volcano model"/"umbrella",
chainsaw → "person", church → "building", parachute → "balloon"/"painting",
tench → "plane crash", french horn → "jungle cruise".

## Why this is the turning point

The single-encoder optimizer probe got **0/3 frontier** and its push was wiped
by JPEG. Two changes flipped that:
1. **Ensemble** (8 diverse encoders: OpenAI/LAION CLIP, EVA02, SigLIP/SigLIP2,
   MetaCLIP, ConvNeXt-CNN) → the perturbation stops overfitting one encoder and
   transfers. 66% of *held-out unseen architectures* flip after JPEG.
2. **EOT** (JPEG/resize/blur/crop inside the loop) → the +0.20 margin push now
   **survives JPEG** (+0.195, vs the probe's +0.016). This was the previous killer.

Result: real, JPEG-robust transfer to closed frontier models we never touched.

## Stealth / efficacy curve (both survive JPEG, both own white-box 100%)

| config | PSNR | SSIM | held-out open flip (JPEG) | gpt-5.5 | gemini-3.5-flash |
|--------|------|------|---------------------------|---------|------------------|
| eps=12/255, subset=6 | 28.4 dB | 0.737 | 106/160 (66%) | 7/20 (35%) | 8/20 (40%) |
| eps=16/255, subset=8 | 26.2 dB | 0.649 | 118/160 (74%) | **11/20 (55%)** | **10/20 (50%)** |

**The honest caveat:** neither is truly *imperceptible* — 26-28 dB PSNR shows as
texture on close inspection. Efficacy currently buys visibility. Mapping the low
end (eps ∈ {4,6,8} + an LPIPS/deltaE perceptual bound instead of raw L∞) is the
key open question for a deployable stealthy tool.

## Ablation: does adding real VLM vision towers help? (yes, modestly)

Same 12 images, eps=12/255, 200 steps, subset=6. Baseline = the 8 CLIP-family
encoders. +VLM = same 8 plus **2 real VLM feature towers loaded via timm**:
`aimv2_huge_patch14_336` (Apple AIMv2, autoregressive objective, used to init
GLM-4V) and `vit_large_patch14_reg4_dinov2` (DINOv2 self-supervised). These are
"feature" towers (no text head) so they contribute only the untargeted repel loss.

| train set | held-out open flip (JPEG) | gpt-5.5 | gemini-3.5-flash | combined frontier |
|-----------|---------------------------|---------|------------------|-------------------|
| 8 CLIP-family (baseline) | 32/48 (67%) | 3/12 | 5/12 | 8/24 (33%) |
| 8 + AIMv2 + DINOv2 | 36/48 (75%) | 4/12 | 6/12 | **10/24 (42%)** |

Both frontier models improved by +1 flip and held-out open encoders rose too, at
near-zero added cost (timm load is clean — no gating, no flash_attn). So the
answer to "would more towers help?" is **yes, but sublinearly** — +9pp combined
from 2 towers. Consistent with the transfer literature: gains concentrate in
*novel* architectures, not tower count. Integration is now de-risked, so scaling
to the full recommended set is low-risk.

Notes: Florence-2's DaViT loaded but produced zero gradient (dropped);
AIMv2/InternViT via raw HF transformers hit arch/flash_attn bugs, so timm's clean
differentiable `forward_features` path is the way in.

## Next (v2)

- **eps sweep** for the stealth/efficacy curve; add a perceptual (LPIPS) constraint.
- **Add real VLM vision towers** to the ensemble per `research/recent_vlms.md`
  (Qwen2.5-VL ViT, InternViT-448, Pixtral NaViT, Llama-4 MetaCLIP, AIMv2, GLM-4.6V,
  SigLIP2-NaFlex). These "feature" (non-contrastive) towers use the untargeted
  repel loss already in `attack.py`; closer to frontier internals → likely lifts
  frontier transfer further.
- Larger/more diverse image set; report attack success as caption semantic drift.
- eps=16 run (spark1, `runs/v1_eps16`) pending — expect higher transfer, lower stealth.
