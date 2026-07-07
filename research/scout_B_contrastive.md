# Scout B: Contrastive / Caption-Aligned Image-Text Encoders

**Date:** 2026-07-07  
**Agent:** B (CLIP-style dual towers)  
**Goal:** Differentiable image features + text tower for targeted decoy steering in PGD ensemble  
**Method:** Config-only inspection (no full weight download); CPU `open_clip.list_pretrained()` (196 tags); HF Hub search; `transformers==5.13.0` config probe

---

## Already in ensemble (DEDUP — do not re-propose)

| Model | Notes |
|-------|-------|
| OpenAI CLIP ViT-L/14 | baseline |
| LAION CLIP ViT-H/14, ViT-bigG/14 | OpenCLIP |
| EVA02-L/14-336, EVA02-E/14 | EVA-CLIP |
| SigLIP-SO400M-384 | transformers |
| SigLIP2-L/16-256, SigLIP2-SO400M-378 | transformers |
| MetaCLIP-L/14 | v1 |
| DFN ViT-H/14-378, ViT-L/14 | DataFiltering |
| ConvNeXt-XXL (LAION) | OpenCLIP |
| AIMv2-huge, DINOv2-L | feature towers (not contrastive) |

---

## Ranked summary table

| Rank | Model | Verdict | Lineage / diversity | Res / patch | Embed | Loader | VRAM (est.) |
|------|-------|---------|---------------------|-------------|-------|--------|-------------|
| 1 | `google/siglip2-giant-opt-patch16-384` | **ADD** | SigLIP2 giant — largest public SigLIP2; frontier VLM init proxy | 384 / p16 | 1536 | transformers **or** open_clip `ViT-gopt-16-SigLIP2-384`/`webli` | ~4–6 GB fp16 |
| 2 | `google/siglip2-so400m-patch16-naflex` | **ADD** | SigLIP2 NaFlex — variable aspect/res tokenization (unique attack surface) | native / p16, max 256 patches | 1152 | transformers (`Siglip2Model`) | ~2–3 GB fp16 |
| 3 | `facebook/metaclip-2-worldwide-giant-378` | **ADD** | MetaCLIP-2 (Aug 2025) — multilingual 901k-vocab text tower; giant ViT | 378 / p14 | 1280 | transformers **or** open_clip `ViT-bigG-14-worldwide-378`/`metaclip2_worldwide` | ~6–8 GB fp16 |
| 4 | `facebook/PE-Core-G14-448` | **ADD** | Meta PE-Core (Apr 2025) — SOTA CLIP-style; beats SigLIP2; PLM lineage | 448 / p14 | 1280 | `perception_models` (`pe.CLIP.from_config`) — **not** transformers/open_clip | ~5 GB fp16 (2.35B total) |
| 5 | `visheratin/nllb-clip-large-siglip` | **ADD** | NLLB-200 1.3B text + SigLIP SO400M vision — multilingual decoy steering | 384 / p14 | 1152 | open_clip `nllb-clip-large-siglip`/`v1` | ~3–4 GB fp16 |
| 6 | `google/siglip2-so400m-patch16-512` | MAYBE | SigLIP2 SO400M high-res fixed (vs our 378) | 512 / p16 | 1152 | transformers **or** open_clip `ViT-SO400M-16-SigLIP2-512`/`webli` | ~3 GB fp16 |
| 7 | `google/siglip2-so400m-patch14-384` | MAYBE | patch14 geometry (we have p16-378) — different token grid | 384 / p14 | 1152 | transformers **or** open_clip `ViT-SO400M-14-SigLIP2-378` is closer; p14-384 is HF-only | ~2.5 GB |
| 8 | `UCSC-VLAA/ViT-bigG-14-CLIPA-336-datacomp1B` | MAYBE | CLIPA efficient-scaling recipe; bigG @ 336px | 336 / p14 | 1280 | open_clip `ViT-bigG-14-CLIPA-336`/`datacomp1b` | ~5 GB |
| 9 | `jinaai/jina-clip-v2` | MAYBE | Jina CLIP v2 — 512px RoPE ViT + jina-embeddings-v3 text; Matryoshka | 512 / p14 | 1024 | transformers `trust_remote_code=True` | ~2 GB |
| 10 | `timm/MobileCLIP2-L-14-OpenCLIP` | MAYBE | Apple MobileCLIP2 — FastViT/CNN diversity; DFN-DR2B data | 224 / p14 | 768 | open_clip `MobileCLIP2-L-14`/`dfndr2b` | ~1 GB |
| 11 | `google/siglip2-large-patch16-384` | MAYBE | Between our L/16-256 and SO400M — lower priority | 384 / p16 | 1024 | transformers | ~1.5 GB |
| 12 | `Marqo/marqo-fashionSigLIP` | SKIP | Domain-tuned SigLIP base (768d, 224) — redundant vs SigLIP family | 224 / p16 | 768 | open_clip via HF hub | small |
| 13 | `BAAI/EVA-CLIP-8B` | SKIP | 8B+ custom `trust_remote_code`; vision 4096d — too heavy, overlaps EVA | 224 / p14 | 1280 | transformers custom EvaCLIP | ~16+ GB |
| 14 | `UCSC-VLAA/openvision-vit-large-patch14-224` | SKIP | OpenVision v1 — JAX-primary weights; PyTorch load uncertain | 224 / p14 | 768 | open_clip config only; weights JAX | — |
| 15 | `UCSC-VLAA/openvision2-*-vision-only` | SKIP | Vision-only checkpoints on HF — no usable text tower | varies | — | — | — |
| 16 | `EVA02-E-14-plus` | SKIP | Sibling of EVA02-E/14 already in set | 224 / p14 | 1024 | open_clip | redundant |
| 17 | `apple/DFN5B-CLIP-ViT-H-14` (non-378) | SKIP | We have DFN H-378 and L-14 | 224 / p14 | 1024 | open_clip | redundant |

---

## Top-5 “add next” shortlist

1. **`google/siglip2-giant-opt-patch16-384`** — Only giant-scale SigLIP2 public checkpoint; highest frontier-VLM lineage overlap we lack.
2. **`google/siglip2-so400m-patch16-naflex`** — NaFlex native-resolution tokenization is architecturally distinct from all fixed-res encoders in the set.
3. **`facebook/metaclip-2-worldwide-giant-378`** — Newest Meta contrastive family with 901k-token multilingual text tower for targeted decoys across languages.
4. **`facebook/PE-Core-G14-448`** — 2025 Meta SOTA CLIP-style encoder (448px G/14); genuinely novel family beyond SigLIP/MetaCLIP; needs custom loader probe.
5. **`visheratin/nllb-clip-large-siglip`** — NLLB-1.3B text backbone gives unique multilingual caption-aligned decoy directions not covered by English-centric towers.

**GPU probe needed:** PE-Core-G14-448 (custom `perception_models` loader + attention-pool head), SigLIP2-NaFlex (variable-length forward + backward through resize/patchify), NLLB-CLIP (HF text submodule inside open_clip).

---

## SigLIP2 family gap analysis

**We have:** L/16-256, SO400M/16/378  
**Verified on HF (Feb 2025, arxiv:2502.14786):**

| Checkpoint | vs ours | Notes |
|------------|---------|-------|
| `siglip2-giant-opt-patch16-384` | **NEW scale** | vision 1536×40L, text proj 1536, vocab 256k |
| `siglip2-so400m-patch16-naflex` | **NEW arch** | `model_type=siglip2`, no fixed `image_size`; `max_num_patches=256`, `patch_size=16` |
| `siglip2-so400m-patch16-512` | **NEW res** | same SO400M trunk, 512px |
| `siglip2-so400m-patch14-384` | **NEW patch** | patch14 @ 384 (we use p16) |
| `siglip2-large-patch16-384` | partial overlap | between L and SO400M |
| base/*, B/32/* | too small | skip |

**open_clip SigLIP2 tags (15 total, all `webli`):** includes `ViT-gopt-16-SigLIP2-{256,384}`, `ViT-SO400M-16-SigLIP2-{256,384,512}`, `ViT-L-16-SigLIP2-{256,384,512}`, `ViT-B-*`. No NaFlex in open_clip — HF transformers only for NaFlex.

---

## Per-candidate detail

### 1. SigLIP2 Giant OPT — `google/siglip2-giant-opt-patch16-384` ✅ VERIFIED

- **Recency:** 2025-02-17
- **Image tower:** ViT-giant-opt, hidden=1536, 40 layers, patch=16 (implicit), image_size=384
- **Text tower:** yes — hidden=1152, 27L, projection_size=1536, vocab=256000
- **Lineage:** SigLIP2 webli; largest public SigLIP2 — common production VLM init class
- **Load:**
  ```python
  # transformers 5.13
  from transformers import AutoModel, AutoProcessor
  m = AutoModel.from_pretrained("google/siglip2-giant-opt-patch16-384")
  # OR open_clip
  import open_clip
  m, _, prep = open_clip.create_model_and_transforms("ViT-gopt-16-SigLIP2-384", pretrained="webli")
  ```
- **force_quick_gelu:** No (SigLIP uses standard activations)
- **Gated:** No
- **Differentiability:** Low risk — standard ViT forward; config resolves. Full encode path unconfirmed without GPU.
- **Params:** ~2.3B total (2 shard safetensors); vision ~1.1B + text ~1.1B (rough)
- **Verdict:** **ADD** — highest-value SigLIP2 gap

---

### 2. SigLIP2 SO400M NaFlex — `google/siglip2-so400m-patch16-naflex` ✅ VERIFIED

- **Recency:** 2025-02-18
- **Image tower:** siglip2_vision_model, hidden=1152, 27L; **no fixed image_size** in config
- **Preprocessor:** `Siglip2ImageProcessorFast`, `max_num_patches=256`, `patch_size=16` — native aspect-ratio packing
- **Text tower:** yes — siglip2_text_model, 1152d, 27L, vocab=256000
- **Lineage:** SigLIP2 NaFlex variant — architecturally distinct from fixed-res SO400M-378
- **Load:**
  ```python
  from transformers import AutoModel, AutoProcessor
  m = AutoModel.from_pretrained("google/siglip2-so400m-patch16-naflex")
  p = AutoProcessor.from_pretrained("google/siglip2-so400m-patch16-naflex")
  ```
- **force_quick_gelu:** No
- **Gated:** No
- **Differentiability:** **FLAG needs GPU probe** — variable patch count / NaFlex packing must backprop to pixels cleanly
- **Params:** ~860M vision + ~430M text (same width as SO400M)
- **Verdict:** **ADD** — unique tokenization geometry

---

### 3. MetaCLIP-2 Worldwide Giant 378 — `facebook/metaclip-2-worldwide-giant-378` ✅ VERIFIED

- **Recency:** 2025-08-16
- **Image tower:** ViT-giant, hidden=1664, 48L, patch=14, image_size=378
- **Text tower:** yes — hidden=1280, 32L, vocab=**901629** (multilingual), projection_dim=1280
- **Lineage:** MetaCLIP v2 worldwide — successor to our MetaCLIP-L/14; 2.5B+ token curation
- **Load:**
  ```python
  from transformers import AutoModel, AutoProcessor
  m = AutoModel.from_pretrained("facebook/metaclip-2-worldwide-giant-378")
  # OR open_clip (bigG worldwide 378)
  m, _, prep = open_clip.create_model_and_transforms("ViT-bigG-14-worldwide-378", pretrained="metaclip2_worldwide")
  ```
- **force_quick_gelu:** No in transformers; open_clip also has `-quickgelu` variant if needed
- **Gated:** No
- **Differentiability:** Low config risk; **GPU probe** for encode_text with 901k vocab tokenizer
- **Params:** ~3.5B total (3 safetensor shards); vision ~1.9B
- **Verdict:** **ADD** — giant scale + multilingual text decoys

**Sibling:** `facebook/metaclip-2-worldwide-huge-378` (1280d, 32L vision) — MAYBE if VRAM constrained.

---

### 4. PE-Core G14 448 — `facebook/PE-Core-G14-448` ✅ VERIFIED (README; config.yaml empty)

- **Recency:** 2025-04-11
- **Image tower:** ViT-G/14, width=1536, depth=50, MLP=8960, 16 heads, **448px**, attention-pool (8 heads)
- **Text tower:** yes — width=1280, 24L, CLIP dim=1280, **72 token** context
- **Lineage:** Meta Perception Encoder Core — contrastive CLIP-style; paper claims SOTA over SigLIP2; feeds PLM family
- **Load:**
  ```python
  # Requires facebookresearch/perception_models install
  import core.vision_encoder.pe as pe
  model = pe.CLIP.from_config("PE-Core-G14-448", pretrained=True)
  ```
- **HF repo:** README + `config.yaml` (empty file) + weights; **no** `config.json` / `open_clip_config.json`
- **Gated:** No
- **Differentiability:** **FLAG needs GPU probe** — custom open_clip-fork architecture; intermediate-layer features per paper
- **Params:** 1.88B vision + 0.47B text = **2.35B** (per model card table)
- **Verdict:** **ADD** — highest novelty; integration cost highest

**Siblings:** `PE-Core-L14-336` (0.63B total), `PE-Core-B16-224`, `PE-Core-S16-384`, `PE-Core-T16-384`

---

### 5. NLLB-CLIP Large SigLIP — `visheratin/nllb-clip-large-siglip` ✅ VERIFIED

- **Recency:** 2023-11 (older but unique text tower)
- **Image tower:** timm `vit_so400m_patch14_siglip_384`, 384px, embed 1152
- **Text tower:** yes — **HF `facebook/nllb-200-distilled-1.3B`** via custom_text; linear proj, cls pooler
- **Lineage:** SigLIP vision + NLLB multilingual seq2seq encoder — 200-language caption alignment
- **Load:**
  ```python
  import open_clip
  m, _, prep = open_clip.create_model_and_transforms("nllb-clip-large-siglip", pretrained="v1")
  # weights also at visheratin/nllb-clip-large-siglip on HF
  ```
- **force_quick_gelu:** No
- **Gated:** No
- **Differentiability:** **FLAG needs GPU probe** — heavy NLLB text encoder inside CLIP wrapper
- **Params:** ~1.5B total (SO400M + NLLB-1.3B)
- **Verdict:** **ADD** — unique multilingual decoy geometry

---

### 6. SigLIP2 SO400M 512 — `google/siglip2-so400m-patch16-512` ✅ VERIFIED

- **Image:** 1152d, 27L, image_size=512, patch=16
- **Text:** 1152d, 27L, vocab=256k
- **open_clip mirror:** `ViT-SO400M-16-SigLIP2-512`/`webli`
- **Verdict:** **MAYBE** — meaningful res bump over our 378; same trunk family

---

### 7. SigLIP2 SO400M patch14 384 — `google/siglip2-so400m-patch14-384` ✅ VERIFIED

- **Image:** patch=**14**, image_size=384 (different token lattice vs our p16-378)
- **Verdict:** **MAYBE** — patch-geometry diversity; less scale gain than giant/naflex

---

### 8. CLIPA bigG 336 — `UCSC-VLAA/ViT-bigG-14-CLIPA-336-datacomp1B` ✅ VERIFIED

- **Recency:** 2023-10
- **Image:** bigG ViT, 1664×48L, 336px, embed 1280
- **Text:** standard CLIP text, context 32 (CLIPA short context)
- **Load:** `open_clip.create_model_and_transforms("ViT-bigG-14-CLIPA-336", pretrained="datacomp1b")` or HF hub weights
- **Verdict:** **MAYBE** — training-recipe diversity; older than MetaCLIP2/PE-Core

---

### 9. Jina CLIP v2 — `jinaai/jina-clip-v2` ✅ VERIFIED

- **Recency:** 2024-10
- **Image:** ViT 1024×24L, patch=14, **512px**, RoPE, x_attention, patch_dropout=0.1
- **Text:** wraps `jinaai/jina-embeddings-v3` with LoRA; **use_flash_attn: true** in config
- **Load:** `AutoModel.from_pretrained(..., trust_remote_code=True)`
- **Risk:** flash_attn on text path — disable for PGD or **GPU probe**
- **Verdict:** **MAYBE** — strong retrieval model; integration friction

---

### 10. MobileCLIP2 L/14 — `timm/MobileCLIP2-L-14-OpenCLIP` ✅ VERIFIED

- **Recency:** 2025-09
- **Image:** ViT-L/14 via timm, 224px, embed 768
- **Text:** 12L, 768d, context 77
- **Data:** DFN-DR2B (Apple)
- **Load:** `open_clip.create_model_and_transforms("MobileCLIP2-L-14", pretrained="dfndr2b")`
- **Verdict:** **MAYBE** — efficient/mobile lineage; low frontier overlap but architectural diversity (FastViT siblings S0–S4)

---

## Families investigated but skipped

| Family | Reason |
|--------|--------|
| **OpenVision / OpenVision-2** | HF hosts vision-only OpenVision2; OpenVision v1 weights are JAX orbax — no clean PyTorch dual-tower |
| **EVA-CLIP-8B** | Custom EvaCLIP code; 4096d vision; overlaps EVA02 already in set; extreme VRAM |
| **Jina CLIP v3** | Not found on HF |
| **AIMv2 CLIP-tuned** | No contrastive dual-tower checkpoints found |
| **Marqo fashionSigLIP / ecommerce-L** | Domain-finetuned SigLIP derivatives; base-scale redundant |
| **DFN5B ViT-H-14 (224)** | We have DFN H-378 |
| **MetaCLIP-2 L/14 224** | Downscale vs giant; MetaCLIP-L/14 already present |
| **SigLIP2 base/B variants** | Too small for frontier proxy value |

---

## open_clip enumeration notes (CPU, no weight download)

- **SigLIP2:** 15 tags, all `webli` — covers B/L/SO400M/gopt at multiple resolutions; **no NaFlex**
- **MetaCLIP2:** 5 tags — `ViT-H-14-worldwide*`, `ViT-bigG-14-worldwide*` @ 224 and 378
- **NLLB-CLIP:** 6 tags — base/large × v1/mrl with siglip and non-siglip vision
- **MobileCLIP / MobileCLIP2:** 12 tags — `datacompdr` and `dfndr2b`
- **CLIPA:** 7 tags in `list_pretrained()`; also UCSC-VLAA HF repos with safetensors

---

## Investigation log

- `2026-07-07 08:06` — venv `/tmp/hfscoutB`; `open_clip.list_pretrained()` → 196 total, 91 filtered contrastive families
- `2026-07-07 08:08` — HF config pull: SigLIP2 giant, NaFlex, MetaCLIP2 giant, Jina v2, NLLB, Marqo, MobileCLIP2, OpenVision, EVA-CLIP-8B
- `2026-07-07 08:10` — transformers 5.13: `siglip2`, `metaclip_2` native; `jina_clip` via trust_remote_code
- `2026-07-07 08:12` — PE-Core confirmed contrastive CLIP-style at `facebook/PE-Core-*`; empty config.yaml; specs from README table
- `2026-07-07 08:14` — Final ranking written
