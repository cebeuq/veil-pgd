# Modern VLM Vision Towers — Research for the Training Data Protection Ensemble

**Research date:** 2026-07-06 (web-verified; do not treat as memory).  
**Platform:** 2× DGX Spark (GB10, 128 GB unified, aarch64, CUDA 13, torch 2.12+cu130, transformers 5.13, timm 1.0.27, open_clip 3.3).  
**Existing v1 ensemble:** 8 open_clip contrastive encoders + timm `aimv2_huge_patch14_336` + `vit_large_patch14_reg4_dinov2`.  
**Goal:** add **architecturally distinct**, **differentiable** vision towers from 2025–2026 VLMs; dedupe by encoder family; hold out gpt-5.5 / gemini-3.5-flash for transfer.

---

## 1. Recommended distinct-tower set (add ~8 to v1)

Ranked for **novel encoder families** not already covered by v1 CLIP/SigLIP2/EVA/MetaCLIP/ConvNeXt + timm AIMv2/DINOv2.

| Priority | Tower ID | HF repo (verified ✓) | Encoder family | Vision params | fp16 weights | batch-1 backprop (est.) | timm? | License / gating |
|----------|----------|----------------------|----------------|--------------:|-------------:|------------------------:|-------|------------------|
| **1** | **MoonViT** | `moonshotai/MoonViT-SO-400M` ✓ | Native-res ViT (SigLIP-SO400M **init**, Moonshot continual pretrain) | ~400M | ~0.8 GB | ~3–8 GB (variable tokens) | No | MIT, **ungated** |
| **2** | **MiniMax-M3-ViT** | `MiniMaxAI/MiniMax-M3` ✓ | **Conv3d patch + CLIP-style encoder + 3D RoPE** (T/H/W) | ~400–600M† | ~0.8–1.2 GB | ~4–10 GB (+ `grid_thw`) | No | **MiniMax Community License** (commercial notice / revenue gate); **ungated** download |
| **3** | **Gemma4-ViT** | `google/gemma-4-31B` ✓ | Custom ViT: learned 2D pos + 2D RoPE + **soft-token budget** (70–1120) | ~550M | ~1.1 GB | ~5–12 GB | No | Apache-2.0 (Gemma 4); HF **ungated** at check time |
| **4** | **InternViT-300M** | `OpenGVLab/InternVL3_5-8B-HF` ✓ | **InternViT** (QK-norm, RMSNorm, 448² dynamic tiles) | ~304M | ~0.6 GB | ~2–6 GB/tile | Partial‡ | MIT; **ungated** |
| **5** | **Pixtral / Ministral-3-ViT** | `mistralai/Ministral-3-8B-Instruct-2512` ✓ | **Pixtral-ViT** (400M, patch 16, **2D RoPE**, variable native res) | ~400M | ~0.8 GB | ~3–9 GB | No | Apache-2.0; **ungated** |
| **6** | **Qwen3-ViT** | `Qwen/Qwen3-VL-8B-Instruct` ✓ | **Qwen3-ViT** (SigLIP-2 **init** + dynamic native res + interleaved MRoPE + **DeepStack**) | ~400M | ~0.8 GB | ~3–8 GB (+ `grid_thw`) | No | Apache-2.0; **ungated** |
| **7** | **Llama-4-MetaCLIP-ViT** | `meta-llama/Llama-4-Scout-17B-16E-Instruct` ✓ | MetaCLIP-derived ViT (34L, 448², p14, multi-layer output) | ~350M | ~0.7 GB | ~4–9 GB | No | Llama 4 Community; **gated** HF accept |
| **8** | **MiniMax-VL-01-ViT** | `MiniMaxAI/MiniMax-VL-01` ✓ | 303M ViT + **dynamic multi-patch** grid (336–2016) | ~303M | ~0.6 GB | ~3–8 GB (multi-patch) | No | MiniMax open weights; `trust_remote_code` |

†MiniMax M3 vision config: 32 layers, hidden 1280, 16 heads ([transformers MiniMax-M3-VL docs](https://huggingface.co/docs/transformers/model_doc/minimax_m3_vl)).  
‡InternViT weights live inside HF checkpoints; standalone `OpenGVLab/InternViT-6B-448px-V2_5` exists but **flash_attn** is commonly expected in upstream code paths.

**Do NOT add as separate towers (dedupe with v1 or each other):**

| Skip | Reason |
|------|--------|
| **Qwen3.5** (all sizes) | Vision tower **reuses Qwen3-VL encoder**; only removes DeepStack ([HF Qwen3.5 docs](https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_5), [MNN Qwen3.5 discussion](https://github.com/alibaba/MNN/discussions/4354)) |
| **GLM-4.6V / 4.5V / 4.1V** | **AIMv2-Huge init** — v1 already has `aimv2_huge_patch14_336` via timm ([GLM-V paper](https://arxiv.org/html/2507.01006v6)) |
| **Kimi K2.7-Code** (full 1T) | Vision = **same MoonViT** as Kimi-VL/K2.6 ([K2.7 README](https://huggingface.co/moonshotai/Kimi-K2.7-Code)); use `MoonViT-SO-400M` instead of 595 GB download |
| **Kimi-VL-A3B** | Same **MoonViT-SO-400M** backbone as standalone repo |
| **InternVL3.5-38B** (for diversity) | Same **InternViT-6B** family as 300M, just wider — add only if you need scale, not diversity |
| **Mistral Large 3 / Pixtral-12B** | Same **PixtralVisionModel** family as Ministral 3 ([Mistral 3 blog](https://mistral.ai/news/mistral-3), [deprecated Pixtral Large](https://mistral.ai/news/pixtral-large/)) |
| **DeepSeek-VL2, Molmo2, MiniCPM-V, Ovis2.5** | Vision = **SigLIP / SigLIP2** (already in v1 open_clip set) |
| **Gemma 4 12B Unified** | **No separate vision encoder** — patches/audio projected into LLM embed space ([HF Gemma 4 blog](https://huggingface.co/blog/gemma4)) |

**128 GB practical subset (6 towers):** MoonViT, MiniMax-M3-ViT, Gemma4-ViT, InternViT-300M, Pixtral/Ministral-3, Qwen3-ViT.

---

## 2. Encoder-family dedupe map

```mermaid
flowchart TB
  subgraph covered_v1["Already in v1 ensemble"]
    CLIP[OpenAI/LAION CLIP L/H/bigG]
    SIG2[SigLIP2 SO400m + L]
    EVA[EVA02-L/E]
    MC[MetaCLIP-L]
    CN[ConvNeXt-XXL]
    AIM[AIMv2-Huge timm]
    DINO[DINOv2-L timm]
  end

  subgraph add_distinct["Recommended v2 adds"]
    MV[MoonViT native-res]
    M3[MiniMax-M3 Conv3d+3D-RoPE]
    G4[Gemma4 soft-token ViT]
    IV[InternViT custom]
    PX[Pixtral 2D-RoPE NaViT]
    Q3[Qwen3-ViT MRoPE+DeepStack]
    L4[Llama4 MetaCLIP ViT]
  end

  subgraph collapse["User-named models → same encoder"]
    Q35[Qwen3.5] --> Q3
    K27[Kimi K2.7] --> MV
    KVL[Kimi-VL] --> MV
    GLM[GLM-4.6V] --> AIM
    PT[Pixtral-12B / Mistral Large 3] --> PX
    MVL[MiniMax-VL-01] -.older sibling.-> M3
  end
```

| Encoder family | Representative HF load | Collapsed models |
|----------------|---------------------|------------------|
| **SigLIP2 / SigLIP** | v1 `siglip2-so400m-378`, etc. | Qwen3-ViT†, DeepSeek-VL2, Molmo2, Ovis2.5, MiniCPM-V |
| **Qwen3-ViT wrapper** | `Qwen/Qwen3-VL-8B-Instruct` `.visual` | Qwen3-VL, **Qwen3.5** (no DeepStack) |
| **MoonViT** | `moonshotai/MoonViT-SO-400M` | Kimi-VL, **Kimi K2.7-Code** |
| **MiniMax M3 ViT** | `MiniMaxAI/MiniMax-M3` `.vision_tower` | **MiniMax M3** (native multimodal, Jun 2026) |
| **MiniMax-VL-01 ViT** | `MiniMaxAI/MiniMax-VL-01` | Pre-M3 MiniMax vision (Jan 2025) |
| **AIMv2-Huge** | timm `aimv2_huge_patch14_336` | **GLM-4.6V**, GLM-4.5V, GLM-4.1V |
| **InternViT** | `InternVL3_5-*-HF` `.vision_tower` | **InternVL3.5** all sizes |
| **Pixtral-ViT** | `Ministral-3-*` / `Pixtral-12B-2409` | Mistral Small 3.1, **Ministral 3**, Mistral Large 3 |
| **Gemma4-ViT** | `google/gemma-4-31B` `Gemma4VisionModel` | Gemma 4 31B/26B/E2B/E4B (not 12B Unified) |
| **MetaCLIP ViT (Llama 4)** | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | Llama 4 Scout/Maverick |

†Qwen3-ViT is **continuously trained from SigLIP-2** ([Qwen3-VL technical report §3.1](https://arxiv.org/pdf/2511.21631)) — partially redundant with v1 SigLIP2 contrastive towers, but the **VLM-finetuned weights + MRoPE/DeepStack forward path** are still a distinct attack surface. Include if you want Qwen-lineage transfer; skip if minimizing SigLIP2 redundancy.

---

## 3. Per-model findings (user list + 2026 extras)

### 3.1 Qwen3-VL

| Field | Value |
|-------|-------|
| **Exists** | Yes — dense/MoE instruct/thinking variants; flagship report **2025-11** ([arxiv 2511.21631](https://arxiv.org/pdf/2511.21631)) |
| **Vision tower** | **Qwen3-ViT**: SigLIP-2 initialization → continued dynamic-res training; **interleaved MRoPE**, **DeepStack** multi-layer ViT→LLM injection, 2×2 spatial merge |
| **Dedupe** | **Partial overlap** with v1 SigLIP2-SO400m; **distinct** from Qwen2.5-VL custom window ViT |
| **HF repo** | `Qwen/Qwen3-VL-8B-Instruct` ✓ (also 2B/4B/32B, MoE 30B-A3B, 235B-A22B) |
| **Vision-only load** | Class: `Qwen3VLVisionModel`; attr: `Qwen3VLForConditionalGeneration.model.visual`; forward: `(hidden_states, grid_thw)` — **not** raw pixels |
| **Dynamic metadata** | **`grid_thw`** `(num_images, 3)` temporal/height/width; processor sets patch flattening |
| **Requirements** | Native transformers ≥5.12; no `trust_remote_code`; no flash_attn required |
| **timm** | No |
| **Params / VRAM** | ~400M; ~0.8 GB fp16; ~3–8 GB batch-1 backprop @ ~1M px budget |
| **License** | Apache-2.0, ungated |

### 3.2 Qwen3.5 (≠ “just a rename” of Qwen3-VL — but same vision encoder)

| Field | Value |
|-------|-------|
| **Exists** | Yes — **Feb 16–Mar 2, 2026** unified multimodal foundation releases ([Qwen GitHub](https://github.com/QwenLM/Qwen3.5), [HF Qwen3.5 docs](https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_5), [VLM survey 2026](https://blog.overshoot.ai/blog/vlm-survey-2026)) |
| **What it is** | **New model line**: every checkpoint is natively multimodal (no separate `-VL` SKU); hybrid **Gated DeltaNet + full attention** text stack |
| **Vision tower** | **Same Qwen3-VL ViT + merger + interleaved MRoPE + dynamic res**; **DeepStack removed** ([MNN Qwen3.5 notes](https://github.com/alibaba/MNN/discussions/4354)) |
| **Dedupe** | **Collapse to Qwen3-ViT family** — do not add both |
| **HF repo** | `Qwen/Qwen3.5-9B` ✓, `Qwen/Qwen3.5-27B`, MoE `Qwen/Qwen3.5-35B-A3B`, etc. |
| **Vision-only load** | `Qwen3_5ForConditionalGeneration` → `.visual` (`Qwen3_5VisionModel`); same `(hidden_states, grid_thw)` signature |
| **Requirements** | transformers 5.13+ (you have it); nightly vLLM/SGLang for full model serving |
| **Usable distinct tower?** | **No** — use `Qwen/Qwen3-VL-8B-Instruct` or smallest Qwen3.5 checkpoint interchangeably for vision weights/path |

### 3.3 Kimi K2.7 + Kimi-VL / MoonViT

| Field | Value |
|-------|-------|
| **K2.7 exists** | Yes — **Kimi K2.7-Code** released **2026-06-12** ([moonshotai/Kimi-K2.7-Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code), [Kimi resources](https://www.kimi.com/resources/kimi-k2-7-code)) |
| **Full vision?** | **Yes** — image + video in API; open weights include **MoonViT 400M** |
| **K2.7 vs K2.6 vision** | **Unchanged MoonViT** (reviews + [aidiffuser/Kimi-K2.7-Code-vision](https://huggingface.co/aidiffuser/Kimi-K2.7-Code-vision) notes byte-identical vision config to K2.6) |
| **Encoder family** | **MoonViT** — native-resolution ViT initialized from **SigLIP-SO400M**, further trained ([MoonViT README](https://huggingface.co/moonshotai/MoonViT-SO-400M)) |
| **Dedupe** | K2.7 ≡ Kimi-VL ≡ `MoonViT-SO-400M` for ensemble purposes |
| **HF repos** | Full model: `moonshotai/Kimi-K2.7-Code` ✓; VL: `moonshotai/Kimi-VL-A3B-Instruct`; **standalone tower**: `moonshotai/MoonViT-SO-400M` ✓ |
| **Vision-only load** | **Preferred:** `AutoModel.from_pretrained("moonshotai/MoonViT-SO-400M", trust_remote_code=True)`; forward: `model(pixel_values, image_grid_hws)` → list of patch tokens |
| **K2.7 full-model path** | Custom code in repo (`kimi_k25_vision_processing.py`); **595 GB** shards; `trust_remote_code=True`; no first-class transformers class |
| **Dynamic metadata** | **`image_grid_hws`** (native res) |
| **Requirements** | `trust_remote_code=True`; flash_attn optional |
| **timm** | No |
| **Params / VRAM** | 400M; ~0.8 GB fp16; ~3–8 GB backprop |
| **License** | Modified MIT (K2.7); MIT (MoonViT standalone) |

### 3.4 MiniMax M3 + MiniMax-VL-01

| Field | Value |
|-------|-------|
| **M3 exists** | Yes — **2026-06-01** ([MiniMax API release notes](https://platform.minimax.io/docs/release-notes/models), [GitHub MiniMax-M3](https://github.com/MiniMax-AI/MiniMax-M3/), [HF MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3)) |
| **Full vision?** | **Yes** — native multimodal from step zero; image + video |
| **M3 vision architecture** | **`MiniMaxM3VLVisionModel`**: Conv3d patch embed, CLIP-style bidirectional encoder layers, **3D RoPE (T/H/W)**, spatial merge + projector ([HF MiniMax-M3-VL docs](https://huggingface.co/docs/transformers/model_doc/minimax_m3_vl)) |
| **MiniMax-VL-01** | **Separate older model** (2025-01-15): 303M ViT + dynamic patch grid + Lightning-Attention LLM ([MiniMax-01 announcement](https://www.minimax.io/news/minimax-01-series-2)) — **not** the M3 tower |
| **Dedupe** | M3 ≠ VL-01; M3 is the modern distinct tower |
| **HF repo** | `MiniMaxAI/MiniMax-M3` ✓ (~428B total MoE; vision tower extractable) |
| **Vision-only load** | `MiniMaxM3VLForConditionalGeneration.from_pretrained(...).model.vision_tower` or load sub-config `MiniMaxM3VLVisionModel`; forward: `(pixel_values, image_grid_thw)` |
| **Dynamic metadata** | **`image_grid_thw`** |
| **Requirements** | transformers ≥5.12 with `MiniMaxM3*` support; full 428B model is impractical — **load vision sub-module only** |
| **timm** | No |
| **Params / VRAM** | Vision ~0.5B class; weights ~1 GB fp16; backprop ~4–10 GB |
| **License** | **MiniMax Community License** — non-commercial OK; commercial requires notice / possible authorization >$20M revenue ([LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)) |

### 3.5 GLM-4.6V (Zhipu / zai-org)

| Field | Value |
|-------|-------|
| **Exists** | Yes — **GLM-4.6V** series (106B + **9B Flash**), Dec 2025 / paper v6 ([GLM-V GitHub](https://github.com/zai-org/GLM-V), [HF GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V), [arxiv 2507.01006](https://arxiv.org/html/2507.01006v6)) |
| **Vision tower** | **AIMv2-Huge** init + 3D conv patch embed + 2D-RoPE + bicubic pos-interp + dynamic native res |
| **Dedupe** | **Same family as v1 timm `aimv2_huge_patch14_336`** — skip unless ablating VLM projector / 3D conv wrapper |
| **HF repo** | `zai-org/GLM-4.6V-Flash` ✓ (9B), `zai-org/GLM-4.6V` (106B) |
| **Vision-only load** | `Glm46VForConditionalGeneration.model.visual` / `get_image_features(pixel_values, image_grid_thw=...)` |
| **Requirements** | `trust_remote_code=True`; transformers ≥4.57 recommended |
| **Usable distinct tower?** | **No** for diversity (AIMv2 duplicate); **maybe** for VLM-specific finetune |

### 3.6 Gemma 4 vision

| Field | Value |
|-------|-------|
| **Exists** | Yes — **2026-04-02** ([Google Gemma 4 blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/), [model card](https://ai.google.dev/gemma/docs/core/model_card_4)) |
| **Vision tower** | **Gemma4VisionModel**: variable aspect ratio, **fixed soft-token budget** (70–1120), learned 2D positions + 2D RoPE, 3×3 pooling; **not SigLIP** ([HF Gemma4 docs](https://huggingface.co/docs/transformers/model_doc/gemma4)) |
| **Dedupe** | **Distinct** from Gemma 3 SigLIP tower and from v1 SigLIP2 |
| **HF repo** | `google/gemma-4-31B` ✓ (also E2B/E4B/26B-A4B); **12B Unified has no vision encoder** |
| **Vision-only load** | `Gemma4VisionModel.from_pretrained("google/gemma-4-31B", subfolder=...)` or extract via `rnagabh/gemma4-vision-encoder`; forward: `(pixel_values, pixel_position_ids, max_soft_tokens=280)` |
| **Dynamic metadata** | **`pixel_position_ids`**, **`max_soft_tokens`** |
| **Requirements** | transformers 5.13; no ImageNet norm — processor handles scaling |
| **timm** | No |
| **Params / VRAM** | ~150M (E2B/E4B) / **~550M (31B)**; ~1.1 GB fp16; ~5–12 GB backprop |
| **License** | Apache-2.0 |

### 3.7 Mistral vision / Pixtral successor

| Field | Value |
|-------|-------|
| **Current line** | **Mistral 3** (Dec 2025): **Ministral 3** 3B/8B/14B + **Mistral Large 3** ([Mistral 3 announcement](https://mistral.ai/news/mistral-3)) |
| **Pixtral status** | Pixtral 12B / Pixtral Large **deprecated** — replaced by newer multimodal models ([Pixtral Large deprecated notice](https://mistral.ai/news/pixtral-large/)) |
| **Vision architecture** | **`PixtralVisionModel`** (~400M): patch 16, **2D RoPE**, native variable resolution ([Pixtral paper 2410.07073](https://arxiv.org/html/2410.07073v2)); reused in Mistral3 (`PixtralVisionConfig` in [Mistral3 docs](https://huggingface.co/docs/transformers/en/model_doc/mistral3)) |
| **Dedupe** | Pixtral-12B ≡ Ministral-3 ≡ Mistral Small 3.1 ≡ Mistral Large 3 (**one** Pixtral tower) |
| **HF repos** | `mistralai/Ministral-3-8B-Instruct-2512` ✓; `mistralai/Mistral-Large-3-675B-Instruct-2512` ✓; legacy `mistralai/Pixtral-12B-2409` ✓ |
| **Vision-only load** | `Mistral3ForConditionalGeneration.model.vision_model` or `PixtralVisionModel.from_pretrained(Pixtral repo)`; `get_image_features(pixel_values, image_sizes=...)` |
| **Dynamic metadata** | **`image_sizes`** `(H, W)` per image |
| **Requirements** | transformers v5 + `mistral-common>=1.8.6` for tokenizer; vision tower itself is standard PyTorch |
| **timm** | No |
| **Params / VRAM** | ~400M; ~0.8 GB fp16; ~3–9 GB backprop |
| **License** | Apache-2.0 |

### 3.8 InternVL3.5 / InternViT

| Field | Value |
|-------|-------|
| **Exists** | Yes — **2025-08-26** ([InternVL3.5 blog](https://internvl.github.io/blog/2025-08-26-InternVL-3.5/), [arxiv 2508.18265](https://arxiv.org/html/2508.18265)) |
| **Vision tower** | **InternViT-300M** (≤14B models) or **InternViT-6B** (38B+); custom ViT w/ QK-norm, RMSNorm, **448² dynamic tiles**, pixel unshuffle |
| **Dedupe** | 300M vs 6B = same family; pick **one** |
| **HF repos** | `OpenGVLab/InternVL3_5-8B-HF` ✓ (300M tower); `OpenGVLab/InternVL3_5-38B-HF` ✓ (6B tower) |
| **Vision-only load** | HF format: `InternVLVisionModel` / `model.model.vision_tower(pixel_values)`; `InternVLForConditionalGeneration.get_image_features` includes projector+pixel shuffle |
| **Requirements** | Official HF checkpoints request `use_flash_attn=True` in model card snippets; **may break without flash_attn** on your stack — test `InternVLVisionModel` alone with SDPA |
| **timm** | No clean timm entry for InternViT-6B at 448 dynamic |
| **Params / VRAM** | 300M: ~0.6 GB / ~2–6 GB; 6B: ~11 GB / ~25–45 GB per tile |
| **License** | MIT |

### 3.9 Other brand-new 2026 open-weight VLMs (brief)

| Model | Release | Vision encoder | Distinct? | Notes |
|-------|---------|----------------|-----------|-------|
| **Molmo2** (Ai2) | 2026-01 | SigLIP2-SO400M | **No** | Skip — SigLIP2 dedupe |
| **Ovis2.5** | 2025-08 | SigLIP2-SO400M NaViT wrapper | **No** | Skip |
| **Llama 4 Scout/Maverick** | 2025-04 | MetaCLIP ViT | **Yes** | Early-fusion MoE; gated Meta HF |
| **Qwen2.5-VL** | 2025-02 | **Custom window ViT** (not SigLIP2) | **Yes** | More distinct from v1 than Qwen3-ViT; consider if Qwen lineage needed |

---

## 4. Minimal load snippets (normalized feature vector for loss)

Pattern for veil-pgd: `feat = F.normalize(pool(patch_tokens).mean(dim=1), dim=-1)` then repel/decoy loss.

### 4.1 MoonViT (recommended Kimi/K2.7 proxy)

```python
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoImageProcessor

repo = "moonshotai/MoonViT-SO-400M"
proc = AutoImageProcessor.from_pretrained(repo, trust_remote_code=True)
vit = AutoModel.from_pretrained(repo, torch_dtype=torch.float16, trust_remote_code=True).cuda().eval()

batch = proc(image, return_tensors="pt").to("cuda", dtype=torch.float16)
tokens = vit(batch.pixel_values, batch.image_grid_hws)[0]          # (T, 4, 1152) or similar
feat = F.normalize(tokens.reshape(tokens.shape[0], -1).mean(0, keepdim=True), dim=-1)
```

### 4.2 MiniMax M3 vision tower

```python
from transformers import AutoConfig, MiniMaxM3VLVisionModel, AutoProcessor

repo = "MiniMaxAI/MiniMax-M3"
cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
vision = MiniMaxM3VLVisionModel.from_pretrained(
    repo, config=cfg.vision_config, torch_dtype=torch.float16,
    device_map="cuda", subfolder=None,  # loads vision weights from full checkpoint
).eval()
# Use MiniMaxM3VLProcessor / model card for pixel_values + image_grid_thw
out = vision(pixel_values=pixel_values, image_grid_thw=image_grid_thw, return_dict=True)
feat = F.normalize(out.last_hidden_state.mean(dim=1), dim=-1)
```

**Note:** Loading only `MiniMaxM3VLVisionModel` avoids the 428B LLM; verify `from_pretrained` maps `vision_tower.*` keys on transformers 5.13.

### 4.3 Gemma 4 vision

```python
from transformers import Gemma4VisionModel, AutoProcessor

repo = "google/gemma-4-31B"
proc = AutoProcessor.from_pretrained(repo)
vision = Gemma4VisionModel.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()

batch = proc(images=image, return_tensors="pt").to("cuda")
out = vision(pixel_values=batch["pixel_values"],
             pixel_position_ids=batch["pixel_position_ids"],
             max_soft_tokens=280)
feat = F.normalize(out.last_hidden_state.mean(dim=0, keepdim=True), dim=-1)  # check pooler output shape
```

### 4.4 InternViT-300M (InternVL3.5 HF)

```python
from transformers import InternVLForConditionalGeneration, AutoProcessor

repo = "OpenGVLab/InternVL3_5-8B-HF"
proc = AutoProcessor.from_pretrained(repo)
model = InternVLForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, device_map="cuda",
    attn_implementation="sdpa",  # if flash_attn unavailable
).eval()

# ViT only (before pixel shuffle projector):
vit_out = model.model.vision_tower(pixel_values, return_dict=True)
feat = F.normalize(vit_out.last_hidden_state.mean(dim=1), dim=-1)
```

### 4.5 Pixtral / Ministral 3

```python
from transformers import Mistral3ForConditionalGeneration, AutoProcessor

repo = "mistralai/Ministral-3-8B-Instruct-2512"
proc = AutoProcessor.from_pretrained(repo)
model = Mistral3ForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, device_map="cuda",
).eval()

out = model.model.get_image_features(pixel_values=pixel_values, image_sizes=image_sizes)
feat = F.normalize(out.last_hidden_state.mean(dim=1), dim=-1)
```

### 4.6 Qwen3-ViT (covers Qwen3-VL; Qwen3.5 without DeepStack)

```python
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

repo = "Qwen/Qwen3-VL-8B-Instruct"
proc = AutoProcessor.from_pretrained(repo)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, device_map="cuda",
).eval()

inputs = proc(images=image, return_tensors="pt").to("cuda")
# hidden_states after patch embed; grid_thw required
hs = model.model.visual(pixel_values=inputs["pixel_values"],
                        grid_thw=inputs["image_grid_thw"])
feat = F.normalize(hs.mean(dim=0, keepdim=True), dim=-1)
```

---

## 5. “Worth the effort” tier (high transfer value, harder plumbing)

| Tower | Why bother | Pain points |
|-------|-----------|-------------|
| **Kimi K2.7 full stack** | Frontier coding VLM transfer target | 595 GB; custom `trust_remote_code`; use **MoonViT-SO-400M** instead for white-box |
| **InternViT-6B** | Strongest open custom ViT | ~11 GB weights; flash_attn expectations; tile memory multiplies |
| **GLM-4.6V wrapper** | Native tool-use VLM path | AIMv2 dedupe; `trust_remote_code`; dynamic `grid_thw` |
| **Llama 4 MetaCLIP** | Meta early-fusion frontier | HF **gated**; EU license domicile restrictions on Llama 4 |
| **MiniMax M3 full VL** | Matches production MiniMax multimodal | 428B MoE; **license** constraints; sparse attn kernels incomplete in transformers |
| **Qwen3.5 MoE 397B** | Latest Qwen native multimodal | Same vision as Qwen3-VL; enormous LLM if loaded whole |

---

## 6. Gotchas for PGD on Spark

1. **Dynamic resolution:** Qwen3*, MiniMax M3, MoonViT, Gemma4, Pixtral, InternVL, GLM — preprocessing must match at attack time; gradients flow through resize/patchify if implemented in torch (prefer processor ops that remain differentiable or freeze grid metadata per step).
2. **flash_attn:** InternVL HF examples pass `use_flash_attn=True`; your v1 notes say raw HF InternViT breaks without it — prefer **`InternVLVisionModel` + SDPA** smoke test first.
3. **Sequential backward:** With 8 v1 + 6–8 v2 towers, run **one tower at a time** accumulating loss on shared `x_adv` to stay under 128 GB.
4. **License:** MiniMax M3 is **not** Apache — confirm compliance before publishing poison artifacts.
5. **Do not double-count:** Loading both timm AIMv2 and GLM-4.6V vision adds little diversity.

---

## 7. References (verified URLs)

- Qwen3-VL report: https://arxiv.org/pdf/2511.21631  
- Qwen3.5 docs: https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_5  
- Qwen3.5 vs Qwen3-VL vision: https://github.com/alibaba/MNN/discussions/4354  
- Kimi K2.7: https://huggingface.co/moonshotai/Kimi-K2.7-Code  
- MoonViT: https://huggingface.co/moonshotai/MoonViT-SO-400M  
- MiniMax M3: https://huggingface.co/MiniMaxAI/MiniMax-M3 — https://huggingface.co/docs/transformers/model_doc/minimax_m3_vl  
- GLM-4.6V paper: https://arxiv.org/html/2507.01006v6  
- Gemma 4: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/ — https://huggingface.co/docs/transformers/model_doc/gemma4  
- Mistral 3: https://mistral.ai/news/mistral-3 — https://huggingface.co/docs/transformers/en/model_doc/mistral3  
- Pixtral: https://arxiv.org/html/2410.07073v2  
- InternVL3.5: https://arxiv.org/html/2508.18265 — https://internvl.github.io/blog/2025-08-26-InternVL-3.5/  
- VLM survey 2026: https://blog.overshoot.ai/blog/vlm-survey-2026  
