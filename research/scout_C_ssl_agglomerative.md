# Scout C: SSL / Agglomerative / Novel Vision Encoders

**Date:** 2026-07-07  
**Agent:** C (self-supervised, distillation, architecturally novel backbones)  
**Goal:** Differentiable feature towers for PGD ensemble (untargeted repel term only — no text head)  
**Method:** HF Hub search + `timm.list_models()` + config/README inspection only (no full weight download); CPU `timm.create_model(..., pretrained=False)` param checks where RAM allowed  
**Env:** `/tmp/hfscoutC` venv (`huggingface_hub`, `timm`, `transformers`, `einops`, `omegaconf`)

---

## Already in ensemble (DEDUP — do not re-propose)

| Tower | Loader | Notes |
|-------|--------|-------|
| `aimv2-huge-336` | timm `aimv2_huge_patch14_336.apple_pt` | autoregressive SSL |
| `dinov2-L-reg` | timm `vit_large_patch14_reg4_dinov2.lvd142m` | DINOv2 SSL |
| CLIP/EVA/SigLIP/SigLIP2/MetaCLIP/DFN/ConvNeXt-XXL | open_clip | contrastive (Agent B) |
| MoonViT, InternViT-300M, MiniMax-M3 | custom | VLM towers (Agent A) |
| PE-Core-G14-448 | `perception_models` | contrastive SOTA (Agent B scout) |

---

## Ranked summary table

| Rank | Model | Verdict | Paradigm | Res / patch | Feat dim | Loader | Params (est.) | VRAM fp16 b=1 (est.) |
|------|-------|---------|----------|-------------|----------|--------|---------------|----------------------|
| 1 | `nvidia/C-RADIOv3-H` | **ADD** | Agglomerative distillation (CLIP+SigLIP2+DINOv2+SAM) | pref 512², max 2048 / p16 | ~1280 (ViT-H CLS) | transformers `trust_remote_code=True` + `einops`, `open_clip` import in modeling | ~650M | 6–10 GB — **GPU probe** |
| 2 | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | **ADD** | SSL ViT (Gram anchoring, iBOT-style) | 256 native (config 224) / p16 | 1280 | **timm** `vit_huge_plus_patch16_dinov3.lvd1689m` **or** transformers `DINOv3ViTModel` | 841M | 6–9 GB |
| 3 | `nvidia/RADIO-L` (AM-RADIO v2.5) | **ADD** | Agglomerative (CLIP+SigLIP+DINOv2+SAM) | pref 768², max 2048 / p16 | 1024 (ViT-L CLS) | transformers `trust_remote_code=True` | ~350M | 4–7 GB — **GPU probe** |
| 4 | `nvidia/C-RADIOv4-1D-H` | **ADD** | Novel 1D token compressor + distill (SigLIP2+DINOv3-7B+SAM3) | pref 512², max 2048 / p16 | variable 1–256 tokens | transformers `trust_remote_code=True` | huge (radio1d_huge) | 8–14 GB — **GPU probe** |
| 5 | `timm/sam2_hiera_large.fb_r1024` | **ADD** | Hierarchical ViT (SAM2 image encoder) | 1024 / MAE pyramid | 1152 | **timm** `num_classes=0` | 212M | 4–8 GB — **GPU probe** |
| 6 | `facebook/vjepa2-vitg-fpc64-384` | **ADD** | JEPA joint-embedding predictive (video SSL) | 384 / p16, 64 frames | 1408 | transformers `VJEPA2Model` | ~1B | 8–12 GB — **GPU probe** (single-frame) |
| 7 | `theaiinstitute/theia-base-patch16-224-cdiv` | **ADD** | Multi-teacher distillation (CLIP+DINOv2+ViT-H) | 224 / p16 | 768 (DeiT-B) | transformers `trust_remote_code=True` + `einops`, `omegaconf` | ~86M | 2–3 GB — **GPU probe** |
| 8 | `timm/aimv2_3b_patch14_448.apple_pt` | MAYBE | Autoregressive image modeling (scale↑) | 448 / p14 | 3072 | **timm** | ~3B | 12–18 GB — **GPU probe** |
| 9 | `facebook/dinov3-convnext-large-pretrain-lvd1689m` | MAYBE | SSL ConvNeXt (CNN diversity) | 224 | 1536 (stage-4) | transformers only (`dinov3_convnext`) | ~200M | 3–5 GB |
| 10 | `timm/convnextv2_huge.fcmae_ft_in22k_in1k_384` | MAYBE | FCMAE masked-autoencoding CNN | 384 | 2816 | **timm** | 657M | 6–10 GB |
| 11 | `facebook/sapiens2-pretrain-0.8b` | MAYBE | Human-centric SSL ViT | 1024×768 / p16 | 1280 | transformers `Sapiens2Model` (not task head) | ~0.8B | 8–12 GB — **GPU probe** |
| 12 | `OpenGVLab/internimage_l_22kto1k_384` | MAYBE | Deformable-conv (DCNv3) hierarchy | 384 | ~1024 (stage-4) | transformers `trust_remote_code=True` | ~240M | 4–6 GB — **GPU probe** |
| 13 | `nvidia/E-RADIO` | MAYBE | Efficient RADIO (multi-res teachers) | pref 512² / p16 | ~1024 | transformers `trust_remote_code=True` | smaller than RADIO-L | 3–6 GB — **GPU probe** |
| 14 | `nvidia/RADIOv2-bigG` | MAYBE | 5-teacher agglomerative (+AIMv2, PaliGemma) | pref 896² / p14 | ~1664 (ViT-g) | transformers `trust_remote_code=True` | ~1.8B | 12–18 GB |
| 15 | `facebook/dinov3-vitl16-pretrain-lvd1689m` | MAYBE | SSL ViT-L (we have DINOv2-L; marginal↑) | 256 / p16 | 1024 | timm `vit_large_patch16_dinov3.lvd1689m` | 303M | 4–6 GB |
| 16 | `facebook/ijepa_vith14_1k` | MAYBE | I-JEPA masked prediction (2023) | 224 / p14 | 1280 | transformers `IJepaModel` | ~630M | 5–7 GB |
| 17 | `facebook/dinov3-vit7b16-pretrain-lvd1689m` | MAYBE | SSL ViT-7B (overkill) | 256 / p16 | 4096 | timm `vit_7b_patch16_dinov3.lvd1689m` | ~7B | 24+ GB |
| 18 | `timm/hiera_large_224.mae_in1k_ft_in1k` | SKIP | MAE Hiera (SAM2-Hiera supersedes) | 224 | 1152 | timm | ~220M | redundant vs SAM2 |
| 19 | `timm/eva02_large_patch14_448.mim_*` | SKIP | EVA MAE — EVA-CLIP family in set | 448 / p14 | 1024 | timm | ~300M | overlaps EVA contrastive |
| 20 | `timm/swinv2_cr_giant_224` | SKIP | SwinV2 — no HF pretrained tag in timm | 224 | 1536 | timm (untrained only) | ~1B | weights unverified |
| 21 | `facebook/PE-Core-G14-448` | SKIP | Contrastive CLIP-style (Agent B) | 448 / p14 | 1280 | `perception_models` | 2.35B | contrastive dedup |
| 22 | `naver/unic` (GitHub only) | MAYBE | Multi-teacher distillation (DINO+iBOT+DeiT+dBOT) | 224 / p16 | 768–1024 | **No HF repo** — torch hub / manual | 86M–300M | loader friction |
| 23 | SAM-CLIP (NVlabs) | SKIP | Agglomerative but **no standalone HF encoder** | — | — | GitHub composite | — | unverifiable on HF |

---

## Top-5 “add next” shortlist

1. **`nvidia/C-RADIOv3-H`** — Newest practical agglomerative encoder (SigLIP2 + DINOv2 + SAM teachers); CLS pooled 1280-d features at up to 2048px; maximally distinct inductive bias vs plain SSL ViTs.
2. **`vit_huge_plus_patch16_dinov3.lvd1689m` (DINOv3-H+)** — 2025 Meta SSL flagship; clean timm `num_classes=0` path; upgrades DINOv2-L with new pretrain recipe while staying ViT-native.
3. **`nvidia/RADIO-L`** — Proven AM-RADIO v2.5 distillation (4 teachers); 768px preferred resolution; smaller/lighter than v3-H if VRAM tight.
4. **`timm/sam2_hiera_large.fb_r1024`** — Hierarchical pyramid + 1024px segmentation encoder; completely different topology from patch-flatten ViTs in the ensemble.
5. **`facebook/vjepa2-vitg-fpc64-384`** — JEPA predictive objective (not contrastive, not DINO); 384px / 1B-scale; needs single-frame forward probe.

**GPU probe needed:** All RADIO variants (custom code + `open_clip` import chain), C-RADIOv4-1D-H (variable-length 1D tokens → pooling), V-JEPA2 (video frames_per_clip=64), SAM2-Hiera (mask-decoder-free forward), Sapiens2 (1024×768), Theia (multi-teacher translator neck).

---

## Family landscape (verified on HF Hub 2026-07-07)

### NVIDIA RADIO / AM-RADIO / C-RADIO / E-RADIO

| Repo | Version | Backbone (from config) | Teachers (from config) | Preferred res |
|------|---------|------------------------|------------------------|---------------|
| `nvidia/RADIO-L` | radio_v2.5-l | `vit_large_patch16_224` | CLIP DFN5B, SigLIP, DINOv2-G, SAM-ViT-H | 768² |
| `nvidia/C-RADIOv3-H` | c-radio_v3-h | `vit_huge_patch16_224` | CLIP, SigLIP2-g, DINOv2, SAM | 512² |
| `nvidia/C-RADIOv2-H` | radio_v2.5-h | (same family as RADIO-H) | CLIP, SigLIP, DINOv2, SAM | 768² |
| `nvidia/RADIOv2-bigG` | radio_v2.5-g | ViT-g patch14 | CLIP, PaliGemma-448, DINOv2, **AIMv2**, SAM | 896² |
| `nvidia/E-RADIO` | e-radio_v2 | `eradio` | CLIP, DINOv2-G, DINOv2-L@1024, SAM | 512² |
| `nvidia/C-RADIOv4-1D-H` | c-radio_v4-h | `radio1d_huge_patch16_224` | **SigLIP2-g, DINOv3-7B, SAM3** | 512² |

**Why diversity:** Only agglomerative family distilling **CLIP + DINO + SAM (+ SigLIP/AIMv2)** into one student. Feature space encodes semantic + geometric + segmentation cues — orthogonal to single-objective DINOv2/AIMv2 already in ensemble.

**Load recipe:**
```python
from transformers import AutoModel
model = AutoModel.from_pretrained(
    "nvidia/C-RADIOv3-H",
    trust_remote_code=True,
    torch_dtype=torch.float16,
    attn_implementation="eager",  # no flash_attn
)
# CLS summary per config feature_summarizer='cls_token'
# RADIO image conditioner expects HF preprocessor (preprocessor_config.json)
```
**Risks:** Modeling code imports `open_clip`, `einops` at import time (verified: fails without `open_clip` installed). Not in timm. No `flash_attn` in config. Gated: **no** (NVIDIA license). **Needs GPU probe** for grad flow through custom `radio_model.py` / spectral reparam paths.

---

### DINOv3 (Meta, 2025)

| Repo | timm name | hidden | layers | patch | native res |
|------|-----------|--------|--------|-------|------------|
| `facebook/dinov3-vitl16-pretrain-lvd1689m` | `vit_large_patch16_dinov3.lvd1689m` | 1024 | 24 | 16 | 256 (timm cfg) |
| `facebook/dinov3-vith16plus-pretrain-lvd1689m` | `vit_huge_plus_patch16_dinov3.lvd1689m` | 1280 | 32 | 16 | 256 |
| `facebook/dinov3-vit7b16-pretrain-lvd1689m` | `vit_7b_patch16_dinov3.lvd1689m` | 4096 | 40 | 16 | 256 |
| `facebook/dinov3-convnext-base-pretrain-lvd1689m` | — (no timm) | [128,256,512,1024] | [3,3,27,3] | — | 224 |
| `facebook/dinov3-convnext-large-pretrain-lvd1689m` | — | [192,384,768,1536] | [3,3,27,3] | — | 224 |

**Why diversity vs DINOv2-L:** Same broad family but **2025 pretrain (LVD-1689M)**, Gram anchoring, optional ConvNeXt variants add **pure-CNN SSL** not covered by contrastive ConvNeXt-XXL.

**Load recipe (preferred — timm):**
```python
import timm
model = timm.create_model(
    "vit_huge_plus_patch16_dinov3.lvd1689m",
    pretrained=True, num_classes=0,
)  # forward -> pooled 1280-d
```
**Risks:** HF weights **gated** (`gated=manual`, license form). transformers `dinov3_vit` loads without `trust_remote_code`. No `flash_attn` requirement seen. CPU param check: `vit_large_patch16_dinov3` = 303M/1024-d; `vit_huge_plus_patch16_dinov3` = 841M/1280-d ✓.

---

### V-JEPA / V-JEPA2 (Meta)

| Repo | Scale | hidden | res | frames/clip |
|------|-------|--------|-----|-------------|
| `facebook/vjepa2-vitl-fpc64-256` | L | 1024 | 256 | 64 |
| `facebook/vjepa2-vith-fpc64-256` | H | 1280 | 256 | 64 |
| `facebook/vjepa2-vitg-fpc64-384` | g | 1408 | 384 | 64 |
| `facebook/ijepa_vith14_1k` | H/14 | 1280 | 224 | image |

**Why diversity:** **Joint-embedding predictive** objective — predicts latent of masked regions/frames, not contrastive or DINO clustering. Different failure modes vs DINO/CLIP.

**Load recipe:**
```python
from transformers import AutoModel
model = AutoModel.from_pretrained("facebook/vjepa2-vitg-fpc64-384")
# Video tensor (B, T, C, H, W) — single-image attack likely needs T=1 or repeat
```
**Risks:** `pipeline_tag=video-classification`; `frames_per_clip=64` in config. **Needs GPU probe** for single-frame / repeated-frame differentiable pooling. I-JEPA is image-native but older (2023).

---

### Theia (The AI Institute, 2024)

**Repo:** `theaiinstitute/theia-base-patch16-224-cdiv` ✓  
**Paradigm:** Distills CLIP-L/14 + DINOv2-L + ViT-H/14 into DeiT-B/16 student.  
**Config verified:** `backbone=facebook/deit-base-patch16-224`, `target_feature_sizes` lists all three teachers, `translator_type=lconv`.  
**Feat dim:** 768  
**Load:** `AutoModel.from_pretrained(..., trust_remote_code=True)` — requires `einops`, `omegaconf`.  
**Verdict:** ADD — lightweight agglomerative tower; robot-learning features may transfer oddly to captioners (good for ensemble diversity). **GPU probe** for which tensor to pool (translator vs backbone).

---

### AIMv2 variants (Apple) — partial dedup

| timm name | Params (est.) | res | vs existing `aimv2-huge-336` |
|-----------|---------------|-----|---------------------------|
| `aimv2_3b_patch14_336.apple_pt` | ~3B | 336 | **scale** diversity |
| `aimv2_3b_patch14_448.apple_pt` | ~3B | 448 | scale + **resolution** |
| `aimv2_huge_patch14_448.apple_pt` | ~630M | 448 | res only — marginal |

**Verdict:** MAYBE `aimv2_3b_patch14_448` only if budget allows; skip more huge variants.

---

### SAM2 / Hiera (Meta)

| timm name | Params | feat | res |
|-----------|--------|------|-----|
| `sam2_hiera_large.fb_r1024` | 212M | 1152 | 1024 |
| `sam2_hiera_base_plus.fb_r896` | ~80M | 896 | 896 |

**HF repos:** `facebook/sam2-hiera-large` (full SAM2 video, `model_type=sam2_video`) — use **timm** for clean encoder-only.  
**Why diversity:** Multi-stage hierarchical attention (Hiera), segmentation pretrain — not in any existing tower.  
**Verdict:** ADD `sam2_hiera_large`. **GPU probe** to confirm `num_classes=0` forward matches `forward_features` pooling.

---

### ConvNeXt-V2 FCMAE (non-contrastive)

**timm:** `convnextv2_huge.fcmae_ft_in22k_in1k_384` — 657M params, 2816-d, 384px.  
**Why diversity:** Pure **convolutional** FCMAE SSL — distinct from contrastive `convnext-xxl-laion2b` ViT-style tower.  
**Verdict:** MAYBE (heavy; add if CNN SSL gap matters).

---

### DINOv3 ConvNeXt (transformers only)

`facebook/dinov3-convnext-large-pretrain-lvd1689m` — `model_type=dinov3_convnext`, depths `[3,3,27,3]`.  
**Verdict:** MAYBE — lighter CNN SSL alternative to ConvNeXtV2 FCMAE; pairs well if DINOv3 ViT added.

---

### Sapiens / Sapiens2 (Meta, human-centric)

| Repo | Role | hidden | res |
|------|------|--------|-----|
| `facebook/sapiens2-pretrain-0.8b` | backbone `Sapiens2Model` | 1280 | 1024×768 |
| `facebook/sapiens2-normal-0.8b` | task head (normal est.) | — | — |

**Verdict:** MAYBE pretrain backbone — human-pose/segmentation SSL features; high-res. Skip task-specific heads. TorchScript-only older `sapiens-pretrain-*-torchscript` repos lack `config.json` (404). **GPU probe**.

---

### InternImage (OpenGVLab)

`OpenGVLab/internimage_l_22kto1k_384` — `model_type=internimage`, DCNv3 `core_op`, channels=160, depths `[5,5,22,5]`.  
**Load:** transformers `trust_remote_code=True` (config loads ✓).  
**Verdict:** MAYBE — deformable conv inductive bias; no timm path.

---

### UNIC / SAM-CLIP (agglomerative, not on HF as encoders)

- **UNIC** (`github.com/naver/unic`, ECCV 2024): ViT-B/L distilled from DINO+iBOT+DeiT+dBOT (and UNIC-L from DINOv2-G + MetaCLIP-H). **No HF model repo found.** Checkpoints on GitHub releases only.
- **SAM-CLIP** (cited alongside AM-RADIO): No standalone `nvidia/SAM-CLIP` or similar on HF. **SKIP** until a vision-only checkpoint appears.

---

### Meta Perception Encoder (PE-Core)

`facebook/PE-Core-G14-448` — README confirms **contrastive vision-language** pretrain (`pipeline_tag: zero-shot-image-classification`). Already scoped to Agent B. **SKIP** for Agent C.

---

## Loader matrix (for `ensemble/encoders.py` integration)

| Tower ID | Backend | Key call | Extra deps | Gated |
|----------|---------|----------|------------|-------|
| `radio-v3-H` | transformers custom | `AutoModel.from_pretrained("nvidia/C-RADIOv3-H", trust_remote_code=True)` | `einops`, `open_clip` | no |
| `dinov3-H+-256` | timm | `timm.create_model("vit_huge_plus_patch16_dinov3.lvd1689m", num_classes=0)` | — | HF yes |
| `radio-L` | transformers custom | `nvidia/RADIO-L` | same as RADIO | no |
| `radio-v4-1D-H` | transformers custom | `nvidia/C-RADIOv4-1D-H` | same + novel pooling | no |
| `sam2-hiera-L` | timm | `timm.create_model("sam2_hiera_large", pretrained=True, num_classes=0)` | — | no |
| `vjepa2-g-384` | transformers | `AutoModel.from_pretrained("facebook/vjepa2-vitg-fpc64-384")` | — | no |
| `theia-base` | transformers custom | `theaiinstitute/theia-base-patch16-224-cdiv` | `einops`, `omegaconf` | no |
| `aimv2-3b-448` | timm | `aimv2_3b_patch14_448.apple_pt` | — | no |
| `dinov3-convnext-L` | transformers | `facebook/dinov3-convnext-large-pretrain-lvd1689m` | — | HF yes |
| `convnextv2-huge-fcmae` | timm | `convnextv2_huge.fcmae_ft_in22k_in1k_384` | — | no |
| `sapiens2-0.8b` | transformers | `facebook/sapiens2-pretrain-0.8b` → `Sapiens2Model` | — | no |
| `internimage-L` | transformers custom | `OpenGVLab/internimage_l_22kto1k_384` | `trust_remote_code` | no |
| `ijepa-H14` | transformers | `facebook/ijepa_vith14_1k` | — | no |

---

## Differentiability / degeneracy watchlist

| Model | Concern | Status |
|-------|---------|--------|
| DaViT-Florence2 (prior drop) | zero grads | not revisited |
| RADIO | custom spectral reparam + teacher adaptors in repo; ensure inference mode uses student backbone only | **unconfirmed — GPU probe** |
| C-RADIOv4-1D-H | variable token count; must pick fixed K for PGD | **unconfirmed — GPU probe** |
| V-JEPA2 | temporal encoder; image-only input path unclear | **unconfirmed — GPU probe** |
| Sapiens2 | high-res 1024×768 memory | **unconfirmed — GPU probe** |
| InternImage | DCNv3 CUDA ops | usually differentiable; probe on Spark |
| DINOv3 / SAM2 / timm paths | standard timm `num_classes=0` | low risk (DINOv3-L verified 303M CPU) |

---

## Recommended integration order (marginal diversity per VRAM)

1. `nvidia/C-RADIOv3-H` — highest agglomerative novelty  
2. `vit_huge_plus_patch16_dinov3.lvd1689m` — best timm ergonomics + 2025 SSL  
3. `timm/sam2_hiera_large` — architectural outlier (hierarchical, 1024px)  
4. `nvidia/RADIO-L` — if v3-H too heavy or probe fails  
5. `facebook/vjepa2-vitg-fpc64-384` — JEPA objective diversity after probes pass  

---

## Progress log

- 2026-07-07: timm index scanned (dinov3, aimv2, sam2, hiera, convnextv2, swinv2, eva02, beit).  
- HF Hub verified: full NVIDIA RADIO family (v2.5, v3, v4-1D), DINOv3 ViT+ConvNeXt, V-JEPA2, I-JEPA, Theia, Sapiens2, InternImage, SAM2.  
- Configs downloaded (no weights). CPU param checks: DINOv3-L 303M/1024d, SAM2-Hiera-L 212M/1152d, ConvNeXtV2-huge 657M/2816d.  
- PE-Core confirmed contrastive → Agent B. UNIC/SAM-CLIP lack HF encoder checkpoints.
