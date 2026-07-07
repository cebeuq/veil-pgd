# Recent Open-Weight VLMs & Vision Encoders for White-Box EOT-PGD Attacks

Research date: **2026-07-06**. Focus: **2025–2026 releases**, extractable vision towers, **architectural diversity** for ensemble adversarial transfer.

Platform target: **NVIDIA DGX Spark** (aarch64, ~128 GB unified memory, CUDA), PyTorch + HuggingFace `transformers` + `open_clip`.

---

## (a) Recommended ensemble (~10 encoders, diversity-maximized)

Ranked for **distinct vision backbones**, not VLM leaderboard score. VRAM = **fp16 weight memory + rough batch-1 backprop activation overhead** at a representative single-image setting (not multi-tile dynamic-res worst case).

| Rank | Encoder (canonical) | Representative HF repo | Vision params | fp16 weights | batch-1 backprop (est.) | Why include |
|------|---------------------|------------------------|---------------|--------------|-------------------------|-------------|
| 1 | **Qwen2.5-VL Custom ViT** | `Qwen/Qwen2.5-VL-7B-Instruct` | ~400M | ~0.8 GB | ~3–6 GB @ ~1M px | Only widely used **native dynamic-res ViT** with window attention + 2D-RoPE; different from SigLIP stack |
| 2 | **InternViT-300M-448** | `OpenGVLab/InternVL3_5-8B-HF` | ~304M | ~0.6 GB | ~2–5 GB/tile | OpenGVLab custom ViT + **448px tiling / pixel-shuffle**; distinct from NaViT and SigLIP |
| 3 | **InternViT-6B-448** *(optional heavy)* | `OpenGVLab/InternVL3_5-38B-HF` | ~5.5B | ~11 GB | ~25–45 GB/tile | Largest open **custom** ViT in mainstream VLMs; use if memory allows |
| 4 | **Pixtral-ViT** | `mistralai/Pixtral-12B-2409` | ~400M | ~0.8 GB | ~3–8 GB (variable res) | **RoPE-2D NaViT**, patch 16, no fixed square resize |
| 5 | **Llama 4 MetaCLIP vision** | `meta-llama/Llama-4-Scout-17B-16E` | ~300–400M (34L ViT) | ~0.7 GB | ~4–8 GB @ 448² | Meta **MetaCLIP-derived** encoder (not SigLIP); early-fusion model but tower is extractable |
| 6 | **Mllama 3.2 dual-stage vision** | `meta-llama/Llama-3.2-11B-Vision-Instruct` | ~1.2B (40L, 1280-d) | ~2.4 GB | ~6–12 GB | **Two-stage ViT + gated global encoder + multi-layer concat**; unique vs single-tower designs |
| 7 | **AIMv2-1B** | `apple/aimv2-1B-patch14-448` | ~1.2B | ~2.4 GB | ~6–10 GB @ 448² | **Autoregressive multimodal pretraining** objective (not contrastive SigLIP/CLIP) |
| 8 | **GLM-4.6V-Flash vision** | `zai-org/GLM-4.6V-Flash` | ~600M (AIMv2-Huge init) | ~1.2 GB | ~4–9 GB | AIMv2 init + **3D patch embed + spatial merge conv**; differs from standalone AIMv2 |
| 9 | **SigLIP2-SO400M NaFlex** *(one SigLIP family rep)* | `google/siglip2-so400m-patch16-naflex` | ~400M | ~0.8 GB | ~3–7 GB | Strong **2025 contrastive** anchor with **native aspect ratio** (NaFlex); avoid adding more SigLIP2 VLMs |
| 10 | **DFN CLIP ViT-H-14-378** | `apple/DFN5B-CLIP-ViT-H-14-378` | ~630M | ~1.3 GB | ~4–8 GB | **Data-filtered CLIP** anchor via `open_clip`; different training recipe from SigLIP |
| 11 | **OpenCLIP ViT-bigG-14** | `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` | ~1.8B | ~3.6 GB | ~10–18 GB | Large **LAION-2B CLIP** scale anchor; complements DFN/SigLIP |

**Practical 128 GB subset (8 towers):** ranks **1, 2, 4, 5, 6, 7, 8, 9** — drop InternViT-6B, ViT-bigG unless running sequentially or offloading.

### Minimal load snippets (vision features only)

#### 1. Qwen2.5-VL Custom ViT (~400M)
```python
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

repo = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(repo, min_pixels=256*28*28, max_pixels=1024*28*28)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, device_map="cuda"
).eval()

# processor -> pixel_values, image_grid_thw
out = model.model.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
patch_embeds = out.last_hidden_state  # raw ViT-side features before LLM merge
```
- **Alignment:** NOT contrastive; patch tokens → merger → LLM space.
- **transformers:** native ≥4.49; no `trust_remote_code`.

#### 2. InternViT-300M / 6B (InternVL3.5)
```python
from transformers import InternVLForConditionalGeneration, AutoProcessor

repo = "OpenGVLab/InternVL3_5-8B-HF"  # 300M tower; use InternVL3_5-38B-HF for 6B
processor = AutoProcessor.from_pretrained(repo)
model = InternVLForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, device_map="cuda"
).eval()

out = model.get_image_features(pixel_values=pixel_values)  # applies vit + pixel-shuffle projector
features = out.last_hidden_state
# Direct ViT only: model.model.vision_tower(pixel_values, return_dict=True).last_hidden_state
```
- **Alignment:** NOT contrastive; InternViT patch features → MLP projector.
- **transformers:** native InternVL HF checkpoints; GitHub-format weights need OpenGVLab loader.

#### 3. Pixtral-ViT (~400M)
```python
from transformers import PixtralVisionModel, AutoProcessor

repo = "mistralai/Pixtral-12B-2409"
processor = AutoProcessor.from_pretrained(repo)
vision = PixtralVisionModel.from_pretrained(repo, torch_dtype=torch.float16, device_map="cuda").eval()

# pixel_values: fixed per patch batch; pass image_sizes for variable resolution
out = vision(pixel_values=pixel_values, image_sizes=image_sizes, return_dict=True)
patch_embeds = out.last_hidden_state
```
- **Alignment:** NOT contrastive; 2-layer MLP connector in full VLM maps to Mistral space.
- **transformers:** native; Apache-2.0.

#### 4. Llama 4 MetaCLIP vision
```python
from transformers import Llama4ForConditionalGeneration, AutoProcessor

repo = "meta-llama/Llama-4-Scout-17B-16E"  # gated
processor = AutoProcessor.from_pretrained(repo)
model = Llama4ForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, device_map="cuda"
).eval()

out = model.get_image_features(pixel_values=pixel_values, vision_feature_select_strategy="default")
patch_embeds = out.last_hidden_state  # 448², patch 14; output includes intermediate layers
# Direct: model.vision_model(pixel_values, return_dict=True)
```
- **Alignment:** NOT contrastive (MetaCLIP pretraining, LLM-aligned in full model).
- **transformers:** ≥4.51; **gated** Meta repo; **EU domicile license restriction** on Llama 4 multimodal weights.

#### 5. Mllama 3.2 dual-stage vision
```python
from transformers import MllamaVisionModel, AutoProcessor

repo = "meta-llama/Llama-3.2-11B-Vision-Instruct"
processor = AutoProcessor.from_pretrained(repo)
vision = MllamaVisionModel.from_pretrained(repo, torch_dtype=torch.float16, device_map="cuda").eval()

out = vision(pixel_values=aspect_ratio_ids=aspect_ratio_mask=..., return_dict=True)
# Concatenated multi-scale features (layers 3,7,15,23,30 + final); 7680-d per token
features = out.last_hidden_state
```
- **Alignment:** NOT contrastive; cross-attn adapter to frozen Llama 3.1 LLM in full model.
- **transformers:** native `Mllama*` classes.

#### 6. AIMv2 standalone (~600M–3B)
```python
from transformers import AutoModel, AutoImageProcessor

repo = "apple/aimv2-1B-patch14-448"
processor = AutoImageProcessor.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, torch_dtype=torch.float16, trust_remote_code=True, device_map="cuda").eval()

inputs = processor(images=image, return_tensors="pt").to("cuda")
out = model(**inputs)
patch_embeds = out.last_hidden_state
```
- **Alignment:** Pretrained with autoregressive image+text decoder; **LiT-tuned variants** (`AIMv2-L`) give zero-shot text direction. Base checkpoints are **not** CLIP-aligned out of the box.
- **transformers:** **`trust_remote_code=True`** required.

#### 7. GLM-4.6V-Flash vision
```python
from transformers import Glm46VForConditionalGeneration, AutoProcessor

repo = "zai-org/GLM-4.6V-Flash"
processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
model = Glm46VForConditionalGeneration.from_pretrained(
    repo, torch_dtype=torch.float16, trust_remote_code=True, device_map="cuda"
).eval()

out = model.model.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
patch_embeds = out.last_hidden_state
```
- **Alignment:** NOT contrastive; AIMv2-Huge initialization, further VLM-trained.
- **transformers:** **`trust_remote_code=True`**; use **`transformers>=4.57.1`** (per NVIDIA NeMo Bridge docs).

#### 8. SigLIP2 standalone (contrastive anchor)
```python
from transformers import Siglip2VisionModel, AutoProcessor

repo = "google/siglip2-so400m-patch16-naflex"
processor = AutoProcessor.from_pretrained(repo)
vision = Siglip2VisionModel.from_pretrained(repo, torch_dtype=torch.float16, device_map="cuda").eval()

out = vision(pixel_values=pixel_values, return_dict=True)
patch_embeds = out.last_hidden_state
# For text-aligned direction: use Siglip2Model + text tower separately
```
- **Alignment:** **Yes — contrastive SigLIP2** (sigmoid loss, Gemma tokenizer text tower in full `Siglip2Model`).
- **transformers:** native ≥4.49 (SigLIP2 added Feb 2025).

#### 9–10. OpenCLIP contrastive anchors
```python
import torch
from open_clip import create_model_from_pretrained, get_tokenizer

# DFN ViT-H-14-378
model, preprocess = create_model_from_pretrained("hf-hub:apple/DFN5B-CLIP-ViT-H-14-378")
tokenizer = get_tokenizer("ViT-H-14")

# ViT-bigG-14
model_bg, preprocess_bg = create_model_from_pretrained(
    "hf-hub:laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
)

with torch.cuda.amp.autocast():
    img_feat = model.encode_image(preprocess(image).unsqueeze(0).cuda())
    txt_feat = model.encode_text(tokenizer(["a photo of a cat"]).cuda())
```
- **Alignment:** **Yes — CLIP contrastive** with native text direction via `encode_text`.
- **Package:** `open_clip_torch` (not HF `transformers` vision class).

---

## (b) Full per-model table (2024–2026 shortlist)

| Model | Org | Release | Vision encoder | Native res / patch | Vision params | fp16 weights | batch-1 backprop | HF repo id(s) | Load vision only | Contrastive? | License | HF / code notes |
|-------|-----|---------|----------------|--------------------|--------------:|-------------:|-----------------:|---------------|------------------|-------------|---------|-----------------|
| **Qwen3-VL-8B** | Alibaba Qwen | 2025-10 | **SigLIP2-SO400M** (+ dynamic 2D-RoPE in VLM) | patch **16**, dynamic | ~400M | ~0.8 GB | ~3–7 GB | `Qwen/Qwen3-VL-8B-Instruct` | `Qwen3VLForConditionalGeneration`; `model.model.get_image_features(...)` or `model.model.visual` | No (VLM projector) | Apache-2.0 | Native transformers; patch_size **16** (not Qwen2.5's 14) |
| **Qwen2.5-VL-7B** | Alibaba Qwen | 2025-02 | **Custom ViT** (32L, h=1280, window attn) | **Dynamic native**, patch **14** | ~400M | ~0.8 GB | ~3–6 GB | `Qwen/Qwen2.5-VL-7B-Instruct` | `Qwen2_5_VLForConditionalGeneration.model.get_image_features` | No | Apache-2.0 | Native; use `min_pixels`/`max_pixels` on processor |
| **Qwen2-VL-7B** | Alibaba Qwen | 2024-08 | Custom ViT (~675M, full attn) | Dynamic, patch 14 | ~675M | ~1.4 GB | ~4–8 GB | `Qwen/Qwen2-VL-7B-Instruct` | Same API as 2.5 (`Qwen2VL*`) | No | Apache-2.0 | Superseded by 2.5 arch; still used in the wild |
| **InternVL3.5-8B** | OpenGVLab | 2025-08 | **InternViT-300M-448px-V2_5** | 448² tiles, dynamic grid | ~304M | ~0.6 GB | ~2–5 GB/tile | `OpenGVLab/InternVL3_5-8B-HF` | `InternVLForConditionalGeneration.get_image_features` | No | MIT | HF + GitHub formats; ViR in Flash variants |
| **InternVL3.5-38B** | OpenGVLab | 2025-08 | **InternViT-6B-448px-V2_5** | 448² tiles | ~5.5B | ~11 GB | ~25–45 GB | `OpenGVLab/InternVL3_5-38B-HF` | same | No | MIT | Heavy; best InternViT diversity |
| **InternVL3-78B** | OpenGVLab | 2025-04 | InternViT-6B | 448² tiles | ~5.5B | ~11 GB | ~25–45 GB | `OpenGVLab/InternVL3-78B` | same | No | MIT | Predecessor to 3.5; same tower family |
| **Molmo2-8B** | Ai2 | **2026-01** | **SigLIP2-SO400M/14/384** | 384² frames | ~400M | ~0.8 GB | ~3–6 GB | `allenai/Molmo2-8B` | Custom Ai2 code; HF weights exist; vision = SigLIP2 | No | Apache-2.0 | Check `transformers` support at install time; paper Jan 2026 |
| **MiniCPM-V-4.5** | OpenBMB | 2025-08 | **SigLIP2-400M** + 3D-Resampler | Dynamic (LLaVA-UHD style) | ~400M | ~0.8 GB | ~3–6 GB | `openbmb/MiniCPM-V-4_5` | `AutoModel` + **`trust_remote_code=True`** | No | Apache-2.0 | Pin **`transformers==4.51.0`** per upstream README |
| **GLM-4.6V** | Zhipu/zai-org | **2025-12** | **AIMv2-Huge** (+ 3D conv, merge) | Dynamic native | ~600M | ~1.2 GB | ~4–9 GB | `zai-org/GLM-4.6V`, `zai-org/GLM-4.6V-Flash` | `Glm46VForConditionalGeneration.model.get_image_features` | No | Apache-2.0 | **`trust_remote_code`**, transformers **≥4.57.1** |
| **GLM-4.5V** | Zhipu/zai-org | 2025-08 | AIMv2-Huge | Dynamic native | ~600M | ~1.2 GB | ~4–9 GB | `zai-org/GLM-4.5V` | `Glm4v*` classes (older naming) | No | Apache-2.0 | MoE 106B total; vision tower small |
| **GLM-4.1V-9B-Thinking** | Zhipu | 2025-07 | AIMv2-Huge | Dynamic | ~600M | ~1.2 GB | ~4–9 GB | `zai-org/GLM-4.1V-9B-Thinking` | `Glm4vForConditionalGeneration` | No | Apache-2.0 | Same vision family as 4.5/4.6 |
| **Pixtral-12B** | Mistral | 2024-09 (2409) | **Pixtral-ViT** (400M, RoPE-2D) | **Variable native**, patch **16** | ~400M | ~0.8 GB | ~3–8 GB | `mistralai/Pixtral-12B-2409` | `PixtralVisionModel` | No | Apache-2.0 | Native transformers |
| **DeepSeek-VL2** | DeepSeek | 2024-12 | **SigLIP-SO400M-384** + tiling | 384² tiles | ~400M | ~0.8 GB | ~3–6 GB/tile | `deepseek-ai/deepseek-vl2` | **`trust_remote_code`**; `DeepseekVLV2ForCausalLM` | No (SigLIP init) | DeepSeek License | **`trust_remote_code=True`** required |
| **Janus-Pro-7B** | DeepSeek | 2025-01 | **SigLIP-L/16/384** (understanding path) | 384² fixed | ~300M | ~0.6 GB | ~2–4 GB | `deepseek-ai/Janus-Pro-7B` | `JanusModel.get_image_features` | No | MIT | Separate VQ encoder for generation |
| **Llama 4 Scout** | Meta | 2025-04 | **MetaCLIP-style ViT** (34L, 448, p14) | 448 base, multi-scale | ~350M | ~0.7 GB | ~4–8 GB | `meta-llama/Llama-4-Scout-17B-16E` | `Llama4ForConditionalGeneration.get_image_features` / `.vision_model` | No | Llama 4 Community (**gated**, EU limits) | Early-fusion MoE; vision tower extractable |
| **Llama 3.2-Vision-11B** | Meta | 2024-09 | **Custom dual-stage ViT** (40L+8L global) | Aspect-ratio buckets, patch 4→1280-d | ~1.2B | ~2.4 GB | ~6–12 GB | `meta-llama/Llama-3.2-11B-Vision-Instruct` | `MllamaVisionModel` | No | Llama 3.2 Community (**gated**) | Distinct from Llama 4; cross-attn to LLM |
| **Gemma 3-4B-it** | Google | 2025-03 | **SigLIP-400M** (frozen, 896²) | 896² + Pan&Scan crops | ~400M | ~0.8 GB | ~4–8 GB | `google/gemma-3-4b-it` | `Gemma3ForConditionalGeneration.get_image_features` → `.vision_tower` | No (SigLIP init) | Gemma Terms | Native; P&S via `do_pan_and_scan=True` |
| **PaliGemma2-3B-pt-448** | Google | 2024-12 | **SigLIP-So400m/14** | 448² (also 224/896 variants) | ~400M | ~0.8 GB | ~2–4 GB | `google/paligemma2-3b-pt-448` | `PaliGemmaForConditionalGeneration.vision_tower` | No | Gemma/PaliGemma open weights | Native `PaliGemma*` classes |
| **SigLIP2-SO400M NaFlex** | Google | 2025-02 | **SigLIP2 ViT-SO400M** | NaFlex variable / patch 16 | ~400M | ~0.8 GB | ~3–7 GB | `google/siglip2-so400m-patch16-naflex` | `Siglip2VisionModel` | **Yes** | Apache-2.0 | Standalone encoder; best SigLIP2 diversity pick |
| **SigLIP2-Giant** | Google | 2025-02 | SigLIP2 ViT-g (1B) | 384² / patch 16 | ~1B | ~2.0 GB | ~8–14 GB | `google/siglip2-giant-opt-patch16-384` | `Siglip2VisionModel` | **Yes** | Apache-2.0 | Heavy contrastive anchor |
| **AIMv2-1B-448** | Apple | 2024-11 (CVPR'25) | **AIMv2 ViT** | 448², patch 14 | ~1.2B | ~2.4 GB | ~6–10 GB | `apple/aimv2-1B-patch14-448` | `AutoModel` + **`trust_remote_code=True`** | No (AR pretrain) | Apple sample-code license | Also 224/336/native-res variants |
| **DFN CLIP ViT-H-14-378** | Apple | 2023-09 (still SOTA CLIP anchor) | ViT-H/14 | 378² | ~630M | ~1.3 GB | ~4–8 GB | `apple/DFN5B-CLIP-ViT-H-14-378` | **`open_clip`**: `create_model_from_pretrained("hf-hub:apple/DFN5B-CLIP-ViT-H-14-378")` | **Yes** | Apple ASCLA | Use `open_clip`, not transformers |
| **OpenCLIP ViT-bigG-14** | LAION/Mosaic | 2022–23 (still used) | ViT-bigG/14 | 224² | ~1.8B | ~3.6 GB | ~10–18 GB | `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` | `open_clip` hf-hub loader | **Yes** | MIT | Strong scale anchor |
| **EVA02-CLIP-E-plus** | BAAI | 2023–24 | EVA02-E/14+ | 224² | ~5.0B total CLIP | ~10 GB | ~20–35 GB | `timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k` | `open_clip.create_model_and_transforms('EVA02-E-14-plus', pretrained='laion2b_s9b_b144k')` | **Yes** | Apache-2.0 | Very heavy; optional 12th anchor |
| **OAI CLIP ViT-L/14@336** | OpenAI | 2021 (baseline) | ViT-L/14 | 336² | ~304M | ~0.6 GB | ~2–4 GB | `openai/clip-vit-large-patch14-336` | `CLIPModel.get_image_features` | **Yes** | MIT | Legacy baseline; still in many pipelines |

*VRAM estimates assume fp16, batch=1, single forward+backward through **vision tower only**, moderate resolution. Dynamic/tiling VLMs can multiply memory by number of tiles.*

---

## (c) Encoder-family grouping

### A. SigLIP / SigLIP2 family (largest reuse cluster — pick **one** for ensemble)

Shared DNA: sigmoid contrastive pretraining, Gemma tokenizer (SigLIP2), ViT-SO400M/L/g variants.

| Vision backbone | Used by (2025–26) | Notes |
|-----------------|-------------------|-------|
| **SigLIP2-SO400M** (patch14/16, 384) | Qwen3-VL, Molmo2, MiniCPM-V 4.5 | Default 2025 VLM anchor; Qwen3 adds dynamic 2D-RoPE wrapper |
| **SigLIP-SO400M** (patch14, 384/448) | DeepSeek-VL2, PaliGemma2, Gemma 3 | Pre-SigLIP2 but still dominant |
| **SigLIP-L/16/384** | Janus-Pro understanding encoder | Smaller than SO400M |
| **SigLIP-400M @896** | Gemma 3 (frozen) | Fixed high-res + Pan&Scan |

**Ensemble pick:** standalone `google/siglip2-so400m-patch16-naflex` — **not** another SigLIP2 VLM.

### B. Qwen custom dynamic ViT (distinct from SigLIP)

| Backbone | Used by | Key traits |
|----------|---------|------------|
| **Qwen2.5-VL ViT** (~400M) | Qwen2.5-VL 3B/7B/72B | Window attention, 2D-RoPE, patch 14, native dynamic res |
| **Qwen2-VL ViT** (~675M) | Qwen2-VL | Full attention predecessor |

**Note:** Qwen3-VL **moved to SigLIP2** per [Qwen3-VL technical report (2025-11)](https://arxiv.org/pdf/2511.21631) — do **not** treat Qwen3 as a separate custom ViT.

### C. OpenGVLab InternViT (custom, tiling)

| Backbone | Used by | Key traits |
|----------|---------|------------|
| **InternViT-300M-448** | InternVL3/3.5 ≤14B | 448px tiles, pixel shuffle 4× token reduction |
| **InternViT-6B-448** | InternVL3/3.5 ≥38B | Same recipe, much wider ViT |

### D. Mistral Pixtral-ViT (custom NaViT)

| Backbone | Used by | Key traits |
|----------|---------|------------|
| **Pixtral-ViT ~400M** | Pixtral 12B | RoPE-2D, block-diagonal attn, patch 16, variable shape |

### E. Meta vision (two different eras)

| Backbone | Used by | Key traits |
|----------|---------|------------|
| **Mllama dual-stage ViT** | Llama 3.2 Vision | 32L local + 8L global, intermediate layer concat → 7680-d |
| **MetaCLIP ViT (Llama 4)** | Llama 4 Scout/Maverick | 34L, 448, patch 14; trained with frozen Llama (Meta blog) |

### F. AIMv2 autoregressive encoders

| Backbone | Used by | Key traits |
|----------|---------|------------|
| **AIMv2** (300M–3B) | Standalone Apple checkpoints | AR image-patch + text token prediction |
| **AIMv2-Huge init + VLM mods** | GLM-4.1V / 4.5V / 4.6V | + 3D conv patch embed, 2×2 spatial merge, dynamic res |

### G. CLIP / OpenCLIP / DFN / EVA (contrastive anchors)

| Backbone | Loader | Key traits |
|----------|--------|------------|
| **DFN ViT-H** | `open_clip` + `apple/DFN5B-*` | Data filtering networks, strong IN zero-shot |
| **ViT-bigG-14** | `open_clip` + LAION HF hub | 1.8B-param CLIP scale |
| **EVA02-E-plus** | `open_clip` / timm | 5B-param CLIP; heavy |
| **OAI CLIP** | `transformers.CLIPModel` | Legacy baseline |

### H. DeepSeek unified (dual encoders)

| Path | Encoder | Used by |
|------|---------|---------|
| Understanding | SigLIP-L/384 | Janus, Janus-Pro |
| Generation | VQ tokenizer (not ViT) | Janus-Pro |

For veil-pgd attacks targeting **understanding**, use `JanusModel.get_image_features` (SigLIP-L path only).

---

## (d) Gotchas & operational notes

### Gated / restricted repos
- **Meta Llama 3.2 / Llama 4 / Gemma / PaliGemma**: accept license on HuggingFace before download.
- **Llama 4 Community License**: explicit **restrictions for EU-domiciled users** on multimodal weights (verify current license text before production use).

### `trust_remote_code=True`
Required for: **AIMv2**, **GLM-4.x/4.6V**, **MiniCPM-V**, **DeepSeek-VL2**, parts of **Qwen** finetune tooling (not main Qwen2.5/3 VL classes).

### Huge encoders (avoid loading full VLM for PGD)
| Encoder | Vision params | Comment |
|---------|--------------:|---------|
| InternViT-6B | ~5.5B | Feasible on 128 GB for tower-only fp16, tight with long-sequence tiles + backward |
| EVA02-CLIP-E-plus | ~5B | CLIP text tower adds overhead if kept |
| ViT-bigG-14 | ~1.8B | OK on Spark; still heavy in multi-tower loop |
| SigLIP2-giant | ~1B | Prefer SO400M NaFlex unless need max contrastive capacity |

### Same encoder, different wrappers (don't double-count)
These VLMs **share weights** with standalone encoders above — attack one representative only:
- Qwen3-VL, Molmo2, MiniCPM-V 4.5 → SigLIP2-SO400M
- DeepSeek-VL2, PaliGemma2 → SigLIP-SO400M
- Gemma 3 → SigLIP-400M @896
- GLM-4.5V/4.6V → AIMv2-Huge derivative (attack standalone AIMv2 **or** GLM wrapper, not both unless ablating projector)

### Dynamic resolution / tiling (critical for PGD)
- **Qwen2.5/3-VL, GLM-4.x, Pixtral**: processor controls pixel budget; gradients flow through resize/grid metadata — keep preprocessing **identical** between attack and victim.
- **InternVL**: images split into **448×448 tiles**; ensemble loss should aggregate over tiles.
- **DeepSeek-VL2**: dynamic tiling for ≤2 images; ≥3 images padded to 384² without tiling.
- **Gemma 3**: enable **`do_pan_and_scan=True`** for fair high-res attacks (896 base + crops).

### aarch64 / Spark specifics
- Prefer **`attn_implementation="sdpa"`** (or `flash_attention_2` if built for sm_* on Grace-Blackwell).
- **`open_clip`** and **`timm`** wheels generally work on aarch64; verify CUDA build once per environment.
- Run towers **sequentially** and accumulate ensemble loss if simultaneous backward exceeds 128 GB.

### Uncertain / verify-before-ship repo ids
- **Molmo2** vision checkpoint string in third-party docs sometimes cites `google/siglip-so400m-patch14-384` (SigLIP v1 naming) while paper says SigLIP2 — verify weight hash against `allenai/Molmo2-8B` `config.json` vision entry.
- **InternVL GitHub-format** checkpoints (non `-HF` suffix) may not expose `InternVLForConditionalGeneration` without OpenGVLab scripts.

### transformers version floor (as of mid-2026)
| Model family | Min transformers (guidance) |
|--------------|----------------------------|
| Qwen3-VL | ≥4.57 |
| GLM-4.6V | ≥4.57.1 |
| Llama 4 | ≥4.51 |
| Gemma 3 | ≥4.49 |
| SigLIP2 | ≥4.49 |
| InternVL3.5 HF | ≥4.52 |
| Janus-Pro | ≥4.47 (check local `Janus*` support) |
| MiniCPM-V 4.5 | **pin 4.51.0** per upstream |

---

## References (verified 2026-07-06)

- Qwen3-VL report: https://arxiv.org/pdf/2511.21631  
- Qwen2.5-VL report: https://arxiv.org/abs/2502.13923  
- InternVL3.5: https://arxiv.org/abs/2508.18265  
- Molmo2: https://arxiv.org/html/2601.10611  
- GLM-4.5V/4.6V: https://arxiv.org/abs/2507.01006  
- Pixtral: https://arxiv.org/html/2410.07073  
- Llama 4 blog: https://ai.meta.com/blog/Llama-4-multimodal-intelligence/  
- SigLIP2: https://arxiv.org/abs/2502.14786  
- AIMv2: https://arxiv.org/abs/2411.14402  
- Gemma 3: https://arxiv.org/abs/2503.19786  
- PaliGemma 2: https://arxiv.org/abs/2412.03555  
