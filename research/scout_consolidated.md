# Consolidated encoder-scouting decision (2026-07-07)

Synthesis of three HF scouts (`scout_A_vlm_towers.md`, `scout_B_contrastive.md`,
`scout_C_ssl_agglomerative.md`). Calls here are MINE (final reasoner); Composer 2.5
outputs were validated — all top repos below returned HTTP 200 with the HF token
(Qwen3.5-VL is a confirmed 404; Qwen3-VL is the real one; Llama-4-Scout is now 200
= token has access, contra Scout A's 403).

## Guiding principle (from our own v2 results)
- Extra towers helped frontier transfer ONLY in the low-eps / no-perceptual regime
  (eps6 plain 14 vs 8). So value = **marginal diversity + target-proximity**, not count.
- **Targeted steering > untargeted repel.** Contrastive encoders (text tower) steer toward
  the decoy; feature-only towers just push off-manifold. So prioritize contrastive adds and
  give feature towers a decoy-image target (separate P1 work).
- Frontier proxies (real VLM towers, SigLIP2 lineage) beat generic ImageNet ViTs.

## TIER 1 — add first (high value, cheap load)
| Tower | Type | Why | Load | Steering? |
|-------|------|-----|------|-----------|
| **siglip2-giant-opt-patch16-384** | contrastive | largest public SigLIP2; the lineage most open (and likely frontier) VLMs init from | open_clip `ViT-gopt-16-SigLIP2-384`/webli | ✅ text tower |
| **metaclip-2-worldwide-giant-378** | contrastive | newest Meta contrastive family (Aug 2025), 901k multilingual vocab → cross-lingual decoys | open_clip `ViT-bigG-14-worldwide-378`/metaclip2_worldwide | ✅ |
| **Qwen3-VL-8B vision** (`Qwen3VLVisionModel`) | VLM tower | best open proxy for Qwen/GPT-class captioners; novel patch16 ViT+2D-RoPE, native in tf5.13 SDPA | transformers `Qwen3VLVisionModel` | repel |
| **C-RADIOv3-H** (`nvidia/C-RADIOv3-H`) | agglomerative | ONE tower distilling CLIP+SigLIP2+DINOv2+SAM — punches above weight for transfer diversity | transformers trust_remote_code + open_clip/einops | repel |

## TIER 2 — add after Tier 1 probes pass (diversity / novel geometry)
| Tower | Type | Why | Note |
|-------|------|-----|------|
| **Pixtral NaViT** via Ministral-3 | VLM tower | Mistral/Gemini-Flash-class proxy; ALREADY probed differentiable in earlier v2 work | tf5.13 `PixtralVisionModel` |
| **DINOv3-H+** (`vit_huge_plus_patch16_dinov3`) | SSL | clean timm upgrade of our DINOv2-L; 2025 pretrain | timm, HF-gated (token ok) |
| **siglip2-so400m-patch16-naflex** | contrastive | native variable-res tokenization — distinct attack surface | needs probe (var-len backward) |
| **Gemma-4 unified vision** | VLM tower | closest proxy to Gemini caption stack; architecturally unique ENCODER-FREE patch projector | needs probe |
| **sam2_hiera_large** | SSL/hierarchical | topological outlier (pyramid, 1024px, segmentation pretrain) | timm |

## TIER 3 — heavier / more integration, only if Tier 1-2 pays off
PE-Core-G14-448 (custom `perception_models` loader; SOTA contrastive, high novelty),
GLM-4.6V-Flash vision (1.2B, temporal dim), Molmo OLMo ViT (trust_remote_code, multi-crop),
V-JEPA2-g (JEPA objective; single-frame probe), MetaCLIP-2-worldwide-huge (VRAM-lighter giant),
Llama-4-Scout vision (now token-accessible; MetaCLIP/NaViT-class), AIMv2-3B-448 (scale).

## Explicitly SKIP (dedup with current 17)
Phi-4-MM, Qwen2.5-VL, Gemma-3, DeepSeek-VL2, GLM-4V-9b (EVA), Kimi-VL (MoonViT), Ovis2 (AIMv2),
Idefics3/SmolVLM2/Aria/NVILA (SigLIP), InternVL3.5 (InternViT), EVA-CLIP-8B, DFN-H-224,
EVA02-E-plus, MobileCLIP2 (low frontier overlap), I-JEPA (older), ConvNeXtV2 (unless CNN-SSL gap matters).

## Measurement prerequisites (do BEFORE tower-hunting pays off)
1. Put a REAL VLM tower + a novel family in the HELD-OUT set — currently held-out is all
   CLIP-family, so we literally cannot measure cross-architecture transfer.
2. Rerun at 60 images (n=16 is noisy).
3. Give feature towers a decoy-image feature target so Tier-1 repel-only adds actually steer.

## Everything needs a GPU differentiability probe
Dynamic-res / multi-crop / var-len / custom-code towers were config-inspected only. Probe
recipe = `ensemble/probe_towers.py` pattern: load, `x=rand(1,3,H,W,requires_grad=True)`, forward,
`autograd.grad(feat.float().pow(2).sum(), x)` finite & >0. Run on a Spark when GPUs are free.
