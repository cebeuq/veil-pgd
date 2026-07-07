# Scout A: VLM Vision Towers for PGD Ensemble

**Date:** 2026-07-07  
**Agent:** A (VLM vision towers)  
**Runtime target:** `transformers==5.13`, aarch64, no `flash_attn` (SDPA/eager only)  
**Method:** HF Hub API + `config.json` / modeling `*.py` inspection only (no weight downloads)  
**Already integrated (DEDUP):** MoonViT-SO-400M (Kimi), InternViT-300M-448px-V2_5 (InternVL3.5), MiniMax-M3 vision tower; contrastive: CLIP/SigLIP/EVA/MetaCLIP/DFN/ConvNeXt; features: AIMv2-huge, DINOv2-L

---

## Ranked Summary Table

| Rank | Repo ID | Parent VLM | Verdict | Novelty | Res Mode | ~ViT Params | ~VRAM fp16 |
|------|---------|------------|---------|---------|----------|-------------|------------|
| 1 | `Qwen/Qwen3-VL-8B-Instruct` | Qwen3-VL (Oct 2025) | **ADD** | Novel Qwen3 ViT (not SigLIP) | Native dynamic (patch16, merge2, 2D-RoPE) | ~410M | ~0.8 GB |
| 2 | `mistralai/Ministral-3-8B-Instruct-2512` | Ministral-3 / Pixtral (Jun 2026) | **ADD** | NaViT (Mistral-native) | Dynamic NaViT, patch14, RoPE2D | ~300M | ~0.6 GB |
| 3 | `google/gemma-4-12B-it` | Gemma 4 (2026) | **ADD** | Encoder-free patch projector (no ViT) | Dynamic soft patches (16→48px merge) | ~50M* | ~0.1 GB |
| 4 | `allenai/Molmo-7B-D-0924` | Molmo-D (Dec 2025) | **ADD** | OLMo ViT + multi-crop tiling | Multi-crop dynamic (up to 12×336) | ~300M | ~0.6 GB |
| 5 | `zai-org/GLM-4.6V-Flash` | GLM-4.6V (2025) | **ADD** | GLM4V ViT (Qwen2.5-VL fork, distinct weights) | Dynamic (temporal+spatial merge) | ~1.2B | ~2.5 GB |
| 6 | `baidu/ERNIE-4.5-VL-28B-A3B-PT` | ERNIE-4.5-VL (2025) | **MAYBE** | DFN-RoPE ViT (sep attn heads) | Dynamic merge2 | ~630M | ~1.3 GB |
| 7 | `stepfun-ai/step3` | Step-3 VL (Jan 2026) | **MAYBE** | StepCLIP 63L giant ViT | Fixed 728px (+ patch crops) | ~4.3B | ~8.6 GB |
| 8 | `openbmb/MiniCPM-V-4.6` | MiniCPM-V 4.6 (2025) | **MAYBE** | Window-local SigLIP variant | Tiled 980px + window attn | ~410M | ~0.8 GB |
| 9 | `Kwai-Keye/Keye-VL-2.0-30B-A3B` | Keye-VL 2.0 (2025) | **MAYBE** | Qwen2.5-VL lineage + learnable pos | Dynamic merge2 | ~410M | ~0.8 GB |
| 10 | `rednote-hilab/dots.vlm1.inst` | dots.vlm1 (Aug 2025) | **MAYBE** | Custom 42L ViT (7168-d post-merge) | Dynamic merge2 | ~940M | ~1.9 GB |
| 11 | `microsoft/Phi-4-multimodal-instruct` | Phi-4-MM (Dec 2025) | **SKIP** | SigLIP NaViT (dedup) | Dynamic HD36 | ~400M | ~0.8 GB |
| 12 | `Qwen/Qwen2.5-VL-7B-Instruct` | Qwen2.5-VL (Apr 2025) | **SKIP** | Superseded by Qwen3-VL | Dynamic | ~410M | ~0.8 GB |
| 13 | `google/gemma-3-27b-it` | Gemma 3 (Mar 2025) | **SKIP** | SigLIP SO400M (dedup) | Fixed 896 | ~400M | ~0.8 GB |
| 14 | `deepseek-ai/deepseek-vl2` | DeepSeek-VL2 (Dec 2024) | **SKIP** | SigLIP SO400M init (dedup) | Dynamic | ~400M | ~0.8 GB |
| 15 | `THUDM/glm-4v-9b` | GLM-4V (Mar 2025) | **SKIP** | EVA2-CLIP (dedup EVA02) | Fixed | ~1.0B | ~2.0 GB |
| 16 | `moonshotai/Kimi-VL-A3B-Instruct` | Kimi-VL (2025) | **SKIP** | MoonViT (dedup) | Dynamic merge2 | ~400M | ~0.8 GB |
| 17 | `AIDC-AI/Ovis2-8B` | Ovis2 (Aug 2025) | **SKIP** | AIMv2-huge backbone (dedup) | Dynamic | ~600M | ~1.2 GB |
| 18 | `HuggingFaceM4/Idefics3-8B-Llama3` | Idefics3 (2024) | **SKIP** | SigLIP + anyres (dedup) | Anyres tiled | ~400M | ~0.8 GB |
| 19 | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | SmolVLM2 (Apr 2025) | **SKIP** | SigLIP variant (dedup) | Dynamic longest-edge | ~400M | ~0.8 GB |
| 20 | `rhymes-ai/Aria` | Aria (Apr 2025) | **SKIP** | Idefics3/SigLIP + MoE proj (dedup) | Native anyres | ~400M | ~0.8 GB |
| 21 | `OpenGVLab/InternVL3_5-4B-Instruct` | InternVL3.5 (2025) | **SKIP** | InternViT (dedup) | Dynamic 448 | ~300M | ~0.6 GB |
| 22 | `Efficient-Large-Model/NVILA-Lite-8B` | NVILA (2024) | **SKIP** | SigLIP tower (dedup) | Dynamic S2 | ~400M | ~0.8 GB |
| 23 | `google/gemma-3n-E4B-it` | Gemma 3n (2025) | **SKIP** | MobileNetV5 enc (mobile, not frontier) | Fixed | ~50M | ~0.1 GB |
| 24 | `BAAI/Emu3-Chat` | Emu3 (Oct 2024) | **SKIP** | Generative VQ tokenizer, not caption ViT | VQ latent | N/A | N/A |
| 25 | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | Llama 4 (May 2025) | **UNVERIFIED** | Gated — token lacks access | Unknown | — | — |
| 26 | `mistralai/Pixtral-12B-2409` | Pixtral (legacy) | **SKIP** | Use Ministral-3 instead (same NaViT, newer) | NaViT | ~300M | ~0.6 GB |

\*Gemma-4 vision is not a ViT; param count is the patch projector + pos-embed only (~50M).

---

## Top-5 "Add Next" Shortlist

| # | Tower | One-line justification |
|---|-------|------------------------|
| 1 | **Qwen3-VL vision** (`Qwen3VLVisionModel`) | Best open proxy for Qwen/GPT-class frontier captioners; native dynamic-res ViT with 2D-RoPE + deepstack; first-class in transformers 5.13 with SDPA. **Needs GPU probe** for `image_grid_thw` dynamic-shape backward. |
| 2 | **Pixtral NaViT** via Ministral-3 (`PixtralVisionModel`) | Mistral/Gemini-Flash-class frontier proxy; true dynamic-resolution NaViT with block-diagonal attention; built into transformers 5.13. **Needs GPU probe** for variable `image_sizes` backward. |
| 3 | **Gemma-4 Unified vision embedder** (`Gemma4UnifiedVisionEmbedder`) | Closest open proxy to Gemini 3.5/4 caption stack; architecturally unique encoder-free path (no ViT, no SigLIP overlap); tiny VRAM. **Needs GPU probe** for patch-merge + position-id pipeline. |
| 4 | **Molmo OLMo vision backbone** (`OLMoPretrainedVisionBackbone`) | Allen AI frontier VLM with novel OLMo-style ViT + multi-crop high-res input; maximally distinct inductive bias. `trust_remote_code=True`; flash_attn optional (SDPA fallback in code). **Needs GPU probe** for multi-crop mask backward. |
| 5 | **GLM-4.6V-Flash vision** (`Glm4vVisionModel`) | Zhipu frontier VLM (GLM-4.6V family); larger distinct ViT with temporal patch dim; native in transformers 5.13. High VRAM (~2.5 GB). **Needs GPU probe** for video-frame temporal dim in backward. |

---

## Per-Model Details

### 1. Qwen3-VL — `Qwen/Qwen3-VL-8B-Instruct` — ADD

- **Verified:** HTTP 200, `lastModified=2025-10-15`, not gated
- **Vision tower path:** `Qwen3VLForConditionalGeneration.model.visual` → `Qwen3VLVisionModel`
- **Backbone:** Qwen3-VL ViT (`model_type: qwen3_vl` in vision_config)
- **Architecture:** depth=27, hidden=1152, FFN=4304, heads=16, **patch_size=16**, spatial_merge=2, temporal_patch=2, out_hidden=4096, deepstack indexes [8,16,24]
- **Resolution:** Native dynamic — `image_grid_thw` drives variable token count; 2D rotary pos emb
- **Lineage:** Novel (NOT SigLIP/CLIP-init); evolved from Qwen2.5-VL but patch16 + deepstack + new weights
- **Load recipe (transformers 5.13):**
  ```python
  from transformers import Qwen3VLVisionModel, AutoProcessor
  vt = Qwen3VLVisionModel.from_pretrained(
      "Qwen/Qwen3-VL-8B-Instruct",
      attn_implementation="sdpa",
  )
  # Or extract: full = Qwen3VLForConditionalGeneration.from_pretrained(...); vt = full.model.visual
  ```
  `trust_remote_code=False` (built-in). Weights load from full repo; only vision keys needed.
- **Differentiability:** `_supports_sdpa=True`, `_supports_flash_attn=True`. No hard flash_attn dep. Dynamic `image_grid_thw` shapes are the main risk. **Needs GPU probe.**
- **~410M params / ~0.8 GB fp16**

---

### 2. Ministral-3 / Pixtral NaViT — `mistralai/Ministral-3-8B-Instruct-2512` — ADD

- **Verified:** HTTP 200, `lastModified=2026-06-30`, not gated
- **Vision tower path:** `Mistral3ForConditionalGeneration.model.vision_tower` → `PixtralVisionModel`
- **Backbone:** Pixtral NaViT (`vision_config.model_type: pixtral`)
- **Architecture:** 24 layers, hidden=1024, FFN=4096, heads=16, head_dim=64, **patch_size=14**, image_size=1540 (max canvas), RoPE 2D
- **Resolution:** Dynamic NaViT — per-image `image_sizes` tensor; block-diagonal attention across patches
- **Lineage:** Novel Mistral-native (not SigLIP). Legacy `mistralai/Pixtral-12B-2409` uses same architecture (params.json confirms) but lacks HF config.json — use Ministral-3
- **Load recipe:**
  ```python
  from transformers import PixtralVisionModel, Mistral3ForConditionalGeneration
  vt = PixtralVisionModel.from_pretrained(
      "mistralai/Ministral-3-8B-Instruct-2512",
      attn_implementation="sdpa",
  )
  # Or: Mistral3ForConditionalGeneration.from_pretrained(...).model.vision_tower
  ```
- **Differentiability:** `_supports_sdpa=True`. Variable patch grids per image. **Needs GPU probe** for NaViT block-mask backward.
- **~300M params / ~0.6 GB fp16**

---

### 3. Gemma-4 Unified — `google/gemma-4-12B-it` — ADD

- **Verified:** HTTP 200, `lastModified` 2026, gated=manual (config accessible with token)
- **Vision tower path:** `Gemma4UnifiedForConditionalGeneration.model.vision_embedder` → `Gemma4UnifiedVisionEmbedder`
- **Backbone:** Encoder-free (`model_type: gemma4_unified_vision`) — **NOT a ViT**
- **Architecture:** patch_size=16, pooling_kernel_size=3 → **model_patch_size=48**; mm_embed_dim=3840; factorized 2D pos emb (1120); num_soft_tokens=280; output_proj=3840
- **Resolution:** Dynamic — aspect-ratio-preserving resize to patch budget; 3×3 patch merge
- **Lineage:** **Highly novel** — replaces SigLIP tower with raw-pixel patch projection (confirmed in modeling: "replaces the entire SigLIP-like vision tower")
- **Load recipe:**
  ```python
  from transformers import Gemma4UnifiedForConditionalGeneration
  m = Gemma4UnifiedForConditionalGeneration.from_pretrained(
      "google/gemma-4-12B-it",
      attn_implementation="sdpa",
  )
  ve = m.model.vision_embedder
  feats = m.get_image_features(pixel_values, image_position_ids, return_dict=True).pooler_output
  ```
  Gated (manual approval). No flash_attn in vision path.
- **Differentiability:** Vision path is pure Linear+LayerNorm+RMSNorm — fully differentiable. Preprocessing (patchify/merge) must stay in torch. **Needs GPU probe** for end-to-end pixel→feature path.
- **~50M vision params / ~0.1 GB fp16** (tiny vs ViTs)

---

### 4. Molmo — `allenai/Molmo-7B-D-0924` — ADD

- **Verified:** HTTP 200, `lastModified=2025-12-15`, not gated
- **Vision tower path:** `MolmoForCausalLM.vision_backbone` → `OLMoPretrainedVisionBackbone` → `VisionTransformer`
- **Backbone:** OLMo-style ViT (custom, not in transformers built-in)
- **Architecture:** 24 layers, emb_dim=1024, heads=16, head_dim=64, FFN=4096, patch=14, default 336×336; **multi-crop up to 12 crops** with overlap; vit_layers=[-2,-9] multi-layer features
- **Resolution:** Dynamic multi-crop (MolmoImageProcessor: max_crops=12, overlap margins)
- **Lineage:** **Novel** — Allen AI OLMo ViT, not SigLIP/CLIP
- **Load recipe:**
  ```python
  from transformers import AutoModelForCausalLM
  m = AutoModelForCausalLM.from_pretrained(
      "allenai/Molmo-7B-D-0924",
      trust_remote_code=True,
      attn_implementation="sdpa",
      attention_type="sdpa",  # MolmoConfig field
  )
  vb = m.model.vision_backbone
  ```
  `model_type: molmo` **NOT** in transformers 5.13 CONFIG_MAPPING — requires `trust_remote_code=True`.
- **Differentiability:** Code has flash_attn import but try/except with SDPA fallback (`attention_type="sdpa"`). Multi-crop masking + padding may complicate backward. **Needs GPU probe.**
- **~300M params / ~0.6 GB fp16**

---

### 5. GLM-4.6V-Flash — `zai-org/GLM-4.6V-Flash` — ADD

- **Verified:** HTTP 200, not gated. (Full MoE variant: `zai-org/GLM-4.6V`, `model_type: glm4v_moe`)
- **Vision tower path:** `Glm4vForConditionalGeneration.model.visual` → `Glm4vVisionModel`
- **Backbone:** GLM4V ViT (`model_type: glm4v_vision`)
- **Architecture:** depth=24, hidden=1536, FFN=13696, heads=12, patch=14, image_size=336, spatial_merge=2, temporal_patch=2, out_hidden=4096
- **Resolution:** Dynamic with temporal dimension (video frames padded to temporal_patch_size)
- **Lineage:** Forked from Qwen2.5-VL architecture family but distinct weights/objective; larger FFN than Qwen3
- **Load recipe:**
  ```python
  from transformers import Glm4vVisionModel
  vt = Glm4vVisionModel.from_pretrained("zai-org/GLM-4.6V-Flash", attn_implementation="sdpa")
  ```
  Built-in transformers 5.13. `trust_remote_code=False`.
- **Differentiability:** SDPA supported. Temporal padding for images adds dummy frames. **Needs GPU probe.**
- **~1.2B params / ~2.5 GB fp16**

---

### 6. ERNIE-4.5-VL — `baidu/ERNIE-4.5-VL-28B-A3B-PT` — MAYBE

- **Verified:** HTTP 200, not gated (Paddle variants also exist under `baidu/ERNIE-4.5-VL-*-Paddle`)
- **Vision tower path:** `Ernie4_5_VLMoeForConditionalGeneration.model.vision_model` → `Ernie4_5_VLMoeVisionTransformerPretrainedModel`
- **Backbone:** DFN-RoPE ViT (`DFNRopeVisionBlock`, `attn_sep=true`)
- **Architecture:** depth=32, hidden=1280, FFN=5120 (mlp_ratio=4), heads=16, patch=14, spatial_merge=2, quick_gelu
- **Resolution:** Dynamic merge2 (Qwen2-VL style)
- **Lineage:** DFN-family RoPE ViT — partially overlaps DFN contrastive encoders in ensemble but this is VLM-finetuned with sep-attn
- **Load recipe:**
  ```python
  from transformers import Ernie4_5_VLMoeVisionTransformerPretrainedModel
  vt = Ernie4_5_VLMoeVisionTransformerPretrainedModel.from_pretrained(
      "baidu/ERNIE-4.5-VL-28B-A3B-PT", attn_implementation="eager"  # config default
  )
  ```
  Config sets `attn_implementation: eager` — safe for aarch64. Built-in transformers 5.13.
- **Differentiability:** Eager/SDPA; code references `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` in one path but config defaults eager. **Needs GPU probe.**
- **~630M params / ~1.3 GB fp16**

---

### 7. Step-3 VL — `stepfun-ai/step3` — MAYBE

- **Verified:** HTTP 200, `lastModified=2026-01-29`, not gated
- **Vision tower path:** `Step3VLForConditionalGeneration.model.vision_model` → `StepCLIPVisionTransformer`
- **Backbone:** StepCLIP (63-layer giant ViT, EVA/CLIP-style)
- **Architecture:** 63 layers, hidden=1792, FFN=15360, heads=16, patch=14, image=728, out_hidden=4096
- **Resolution:** Fixed 728px + sub-patch crops (169 image tokens + 81 patch tokens)
- **Lineage:** Novel StepFun architecture (CLIP-style cls+patch, SDPA default in code)
- **Load recipe:**
  ```python
  # model_type step3_vl NOT in transformers 5.13 — trust_remote_code required
  from transformers import AutoModel
  m = AutoModel.from_pretrained("stepfun-ai/step3", trust_remote_code=True, attn_implementation="sdpa")
  vt = m.model.vision_model
  ```
- **Differentiability:** `vision_encoder.py` defaults `attn_implementation="sdpa"`. No flash_attn hard dep. **Needs GPU probe.** VRAM concern (~8.6 GB).
- **~4.3B params / ~8.6 GB fp16**

---

### 8. MiniCPM-V-4.6 — `openbmb/MiniCPM-V-4.6` — MAYBE

- **Verified:** HTTP 200, not gated
- **Vision tower path:** `MiniCPMV4_6ForConditionalGeneration.model.vpm` → `MiniCPMV4_6VisionModel`
- **Backbone:** SigLIP-derived with **window-local attention** (window_kernel_size) + SigLIPResampler
- **Architecture:** 27 layers, hidden=1152, FFN=4304, patch=14, image=980
- **Resolution:** Tiled high-res (image_size=1120 input)
- **Lineage:** SigLIP base but window attention adds locality bias — partial dedup
- **Load recipe:**
  ```python
  from transformers import MiniCPMV4_6VisionModel
  vt = MiniCPMV4_6VisionModel.from_pretrained("openbmb/MiniCPM-V-4.6", attn_implementation="sdpa")
  ```
  Built-in transformers 5.13.
- **Differentiability:** SDPA supported. Window masking should be differentiable. **Needs GPU probe.**
- **~410M params / ~0.8 GB fp16**

---

### 9. Keye-VL-2.0 — `Kwai-Keye/Keye-VL-2.0-30B-A3B` — MAYBE

- **Verified:** HTTP 200, not gated
- **Vision tower path:** `KeyeVL2VisionModel` (standalone class in repo)
- **Backbone:** Qwen2.5-VL derivative with learnable pos emb + pooling head
- **Architecture:** 27 layers, hidden=1152, FFN=4304, patch=14, merge=2, temporal=2
- **Lineage:** Qwen2.5-VL lineage — high dedup risk with Qwen3-VL
- **Load recipe:** `trust_remote_code=True` (`model_type: KeyeVL2` not in transformers 5.13)
- **Differentiability:** Code imports flash_attn for FA2 path; `_supports_sdpa=True` also present. **Needs GPU probe.**
- **~410M params / ~0.8 GB fp16**

---

### 10. dots.vlm — `rednote-hilab/dots.vlm1.inst` — MAYBE

- **Verified:** HTTP 200, `lastModified=2025-08-21`, not gated
- **Vision tower path:** Unknown — **no modeling `*.py` on Hub** (only config/tokenizer/processor JSON)
- **Backbone:** Custom 42-layer ViT, embed_dim=1536, **hidden=7168** (post-merger), patch=14, merge=2
- **Lineage:** Novel large ViT (Xiaohongshu/RedNote)
- **Load recipe:** `model_type: dots_vlm` **NOT** in transformers 5.13. Would need custom code vendoring or upstream transformers PR. Config sets `attn_implementation: flash_attention_2`.
- **Differentiability:** Cannot confirm without modeling code. **Needs GPU probe + engineering work.**
- **~940M params / ~1.9 GB fp16**

---

### SKIP details (abbreviated)

| Model | Skip reason |
|-------|-------------|
| **Phi-4-multimodal** | `vision_siglip_navit.py` = SigLIP NaViT; overlaps SigLIP2 in ensemble |
| **Qwen2.5-VL** | Strict subset of Qwen3-VL family |
| **Gemma-3** | `vision_config.model_type: siglip_vision_model`, hidden=1152, 27L — dedup |
| **DeepSeek-VL2** | `model_name: siglip_so400m_patch14_384` — dedup |
| **GLM-4V-9b** | `EVA2CLIPModel` in `visual.py` — dedup EVA02 |
| **Kimi-VL** | `model_type: moonvit` — dedup |
| **Ovis2** | `backbone_config: apple/aimv2-huge-patch14-448` — dedup AIMv2 |
| **Idefics3 / SmolVLM2 / Aria** | SigLIP vision tower variants — dedup |
| **InternVL3.5** | InternViT — dedup |
| **NVILA** | `vision_tower_cfg.architectures: ["SiglipVisionModel"]` — dedup |
| **Gemma-3n** | MobileNetV5 encoder — mobile-efficient, not frontier caption proxy |
| **Emu3** | Generative visual tokenizer (VQ codebook); not a standard differentiable ViT feature for pixel PGD |
| **Pixtral-12B-2409** | Same NaViT as Ministral-3 but no `config.json` on Hub (only `params.json`) |

---

### UNVERIFIED

| Model | Status |
|-------|--------|
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | **403 gated** — HF token not on authorized list. Cannot inspect config. Likely MetaCLIP/NaViT hybrid per public Llama 4 docs. Re-scout if access granted. |
| `Qwen/Qwen3.5-VL-8B-Instruct` | **404** — does not exist on Hub (Qwen3.5 is text-only as of 2026-07-07) |
| `THUDM/glm-4.6v` | **404** — use `zai-org/GLM-4.6V` instead |
| `PaddlePaddle/ERNIE-4.5-VL-28B-A3B` | **404** — use `baidu/ERNIE-4.5-VL-28B-A3B-PT` |

---

## Additional discoveries (not ranked — quick notes)

| Repo | Note |
|------|------|
| `zai-org/GLM-4.6V` | MoE parent of Flash variant; same vision tower, heavier LLM |
| `zai-org/CogVLM` / `cogvlm-chat-hf` | Older CogVLM; EVA-CLIP lineage — dedup |
| `lmms-lab/llava-onevision-qwen2-7b-ov` | LLaVA wrapper on Qwen2 — no novel tower |
| `litert-community/PaddleOCR-VL-1.6` | OCR-focused, not general caption proxy |

---

## Cross-cutting notes for integration

1. **Extracting towers:** For all built-in transformers 5.13 models, prefer loading the standalone `*VisionModel` class or slicing `state_dict` keys prefixed with `model.visual` / `model.vision_tower` / `model.vision_model` to avoid loading the LLM.

2. **SDPA on aarch64:** Qwen3-VL, Pixtral, GLM-4.6V, MiniCPM-V-4.6, Gemma-4, ERNIE-4.5-VL all declare `_supports_sdpa=True`. Set `attn_implementation="sdpa"` globally.

3. **trust_remote_code:** Required for Molmo, Step-3, Keye-VL. NOT required for top-3 built-ins.

4. **Pooled feature path:** Use `get_image_features(..., return_dict=True)` and mean-pool `last_hidden_state` or use `pooler_output` where available (Qwen3-VL deepstack, Gemma-4 pooler, Pixtral last hidden).

5. **All top-5 need GPU probe** — dynamic resolution, multi-crop, and patch-merge preprocessing were not differentiable-tested on this Mac (config/code inspection only).

---

## Scout metadata

- **Transformers version checked:** 5.13.0
- **Built-in model_types confirmed:** `qwen3_vl`, `glm4v`, `pixtral`, `mistral3`, `gemma4_unified`, `ernie4_5_vl_moe`, `minicpmv4_6`, `phi4_multimodal`, `ovis2`, `aria`, `idefics3`, `smolvlm`, `emu3`
- **NOT built-in:** `molmo`, `dots_vlm`, `step3_vl`, `KeyeVL2`, `kimi_vl`
