# Agent 3 Report - Concrete Engineering on Our Stack

## 1. TL;DR verdict

The blocking reality is real: our useful local caption surrogates are `llama.cpp`
servers on `:8081` / `:8082`, and the OpenAI-compatible surface they expose is
completion/embedding style inference, not ViT hidden states or input gradients
(official server docs: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
White-box work therefore needs a PyTorch/Transformers vision-encoder path on
klaus-3; the Mac should stay the torch-free orchestrator.

The lowest-risk P0 is **not** a full Qwen/Gemma VLM in PyTorch. It is extending
the existing klaus-3 FastAPI vision service (`:8090`) with white-box endpoints
for an already-small contrastive encoder: existing OpenCLIP ViT-B/32 first, then
`google/siglip2-base-patch16-224`. Larger or more VLM-native towers
(SigLIP/SigLIP2 SO400M, InternVL vision tower, Qwen vision tower, Gemma 3 vision
tower) should be lazy-loaded one at a time and usually require unloading at
least one resident llama.cpp surrogate.

## 2. Findings with citations

Repo input note: there is no root `*.plan.md` in this checkout (`find . -maxdepth 1 -name '*.plan.md'` returned empty), so this report is grounded in
`research/BRIEF.md`, `PROJECT_MEMORY.md`, and the current source tree.

### Blocking reality: llama.cpp cannot be our white-box backend

Current code path:

- `src/veil_pgd/targets/llama_server.py` calls `/chat/completions` and parses a JSON label.
- `src/veil_pgd/optimizer/tier_a.py` renders a candidate, runs the llama.cpp targets, and scores **label distance**.
- No current adapter can ask for hidden states, patch tokens, attentions, or gradients.

The official llama.cpp server docs advertise OpenAI-compatible chat/completion/responses/embedding routes, plus native server features, but not autograd or arbitrary intermediate activation export:
https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

Conclusion: for white-box ViT features/gradients, use PyTorch/Transformers or
open_clip on klaus-3. GGUF/llama.cpp can remain a label validator, not the
white-box optimizer.

### 8 GB VRAM reality

Known current klaus-3 layout from project memory:

- `qwen-3.5-4b` llama.cpp on `:8081`: about 1.2 GB VRAM.
- `gemma-4-4b` llama.cpp on `:8082`: about 3.9 GB VRAM.
- FastAPI vision service on `:8090`: about 0.9 GB VRAM.
- Total resident: about **6.1 / 8 GB**, leaving only about **1.9 GB** before CUDA fragmentation and activation memory.

The table below uses Hugging Face model-card / Hub safetensors parameter counts
and estimates FP16/BF16 weight memory as `params * 2 bytes`. This is **weight
memory only**; input gradients need activation memory too, so any row near the
1.9 GB headroom is not safe co-resident. Exact activation VRAM must be measured
on klaus-3.

| Option | Source facts | Est. FP16/BF16 weights | Fits beside current 6.1 GB? | Engineering verdict |
| --- | --- | ---: | --- | --- |
| Existing OpenCLIP ViT-B/32 in `services/vision_service.py` | Existing service uses `open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")`; OpenCLIP docs/model zoo: https://github.com/mlfoundations/open_clip | Already inside current 0.9 GB service | Yes | Best smoke test. Weak transfer, but validates API, gradients, and optimizer plumbing with almost no VRAM risk. |
| OpenAI / LAION CLIP ViT-L/14 | HF card says ViT-L/14 image encoder + text encoder; Hub metadata: 427.6M params. https://huggingface.co/openai/clip-vit-large-patch14 and https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K | 0.80 GiB full model; vision tower roughly 0.56 GiB (derived from config, estimate) | Probably if loaded in the existing `:8090` process and replacing ViT-B/32, not as an extra service | Good P0/P1 upgrade if SigLIP2-base is unstable. Contrastive text direction is well-defined. |
| OpenCLIP ViT-H/14 | LAION HF metadata: 986.1M params. https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K | 1.84 GiB full model | No for gradients; inference is already at the edge | Use only after stopping one llama.cpp surrogate, or skip for SO400M SigLIP2. |
| SigLIP base `google/siglip-base-patch16-224` | HF card: zero-shot image classification, 224px, 0.2B F32 params, image-text retrieval use. https://huggingface.co/google/siglip-base-patch16-224 | 0.38 GiB | Yes | Good fallback. Smaller/older than SigLIP2-base but very easy to fit. |
| SigLIP2 base `google/siglip2-base-patch16-224` | HF card: raw model usable for zero-shot image classification, image-text retrieval, and as a vision encoder; 0.4B F32 params. https://huggingface.co/google/siglip2-base-patch16-224 | 0.70 GiB | Yes | **Recommended P0 white-box model** after ViT-B/32 smoke. Has native text/image direction, manageable VRAM, and better semantic/dense-feature recipe than SigLIP v1. |
| SigLIP SO400M `google/siglip-so400m-patch14-384` | HF card: SigLIP with SO400M/384px variant; Hub metadata: 878M params. https://huggingface.co/google/siglip-so400m-patch14-384 | 1.64 GiB | Inference maybe; gradients likely no | Good P1/P2 transfer candidate, but unload one llama process first. |
| SigLIP2 SO400M `google/siglip2-so400m-patch14-384` | HF card: improved semantic understanding/localization/dense features; Hub metadata: 1.136B params. https://huggingface.co/google/siglip2-so400m-patch14-384 and blog: https://huggingface.co/blog/siglip2 | 2.12 GiB | No | Strong ensemble member, but not co-resident with current stack. Needs scheduled load/unload or cloud. |
| Qwen2.5-VL-3B vision tower | HF card: 3B/7B/72B family, streamlined ViT with window attention, dynamic visual tokens; full model metadata 3.754B BF16 params. https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct | Full: 6.99 GiB. Vision-only: roughly 1.2-1.4 GiB derived from config, speculative. | Full no. Vision-only maybe, but tight for gradients. | Do **not** load full model on 8 GB. P1/P2 only if we can instantiate/load just the visual module and cap `min_pixels/max_pixels`. |
| Qwen3-VL-4B vision tower | HF card/model release: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct and Qwen blog: https://qwen.ai/blog?from=research.latest-advancements-list&id=99f0335c4ad9ff6153e517418d48535ab6d8afef. Hub metadata: 4.438B BF16 params. | Full: 8.27 GiB. Vision-only: roughly 0.8-1.1 GiB from config, speculative. | Full no. Vision-only maybe after custom extraction. | Not P0. Full model cannot fit; vision-only loader is nontrivial and text-direction objective is not native. |
| Gemma-3-4B vision tower | HF card: multimodal Gemma 3 4B. https://huggingface.co/google/gemma-3-4b-it. Technical report says Gemma 3 uses a 400M SigLIP encoder and 896x896 images: https://arxiv.org/html/2503.19786v1. Google developer blog also describes the 896x896 vision path: https://developers.googleblog.com/gemma-explained-whats-new-in-gemma-3/ | Full: 8.01 GiB. Vision-only: about 0.75 GiB weights, but 896px activations are large. | Full no. Vision-only uncertain/tight for gradients. | Not P0. Use SigLIP/SigLIP2 SO400M as the practical Gemma-like proxy first. Also Gemma HF access may be gated. |
| InternVL2.5 / InternVL3 1B vision tower | InternVL2.5 card lists `InternViT-300M-448px-V2_5` vision part for 1B/2B/4B/8B variants. https://huggingface.co/OpenGVLab/InternVL2_5-1B. InternVL3 HF variant: https://huggingface.co/OpenGVLab/InternVL3-1B-hf. Full 1B metadata: 938M BF16 params. | Full: 1.75 GiB. Vision-only: about 0.56 GiB weights from 300M vision part. | Full no in practice; vision-only yes | Best VLM-native P1 candidate after contrastive encoders. 448px and 300M vision tower are plausible on 8 GB. |

Key implication: the P0 model should be **contrastive** (CLIP/SigLIP) because
"score decoy direction" is naturally defined with the text encoder. Qwen/Gemma/
InternVL visual towers are more transfer-relevant, but their vision activations
are not automatically in the same space as text labels unless we use the full
projector/LLM interface or learn a probe. Treat decoy-direction scores on
vision-only VLM towers as speculative until measured.

## 3. Concrete recommendation for OUR stack

### Where to run it

Run white-box ViT work on **klaus-3 in PyTorch**, not on the Mac CPU and not in
the cloud for P0/P1.

- Mac stays orchestration-only, matching `pyproject.toml` and current design.
- Cloud is useful later for large ensemble sweeps, but it adds artifact transfer,
cost, and reproducibility friction before we know whether ViT displacement
predicts caption failure.
- klaus-3 already has torch/open_clip/sentence-transformers/lpips in the
`:8090` service venv, so the cleanest P0 is to extend `services/vision_service.py`
with `/vit/*` endpoints rather than launch a separate permanent CUDA process.

Memory note: a separate `:8091` process is operationally cleaner but costs an
extra CUDA/PyTorch context. With only about 1.9 GB free, P0 should reuse the
existing `:8090` process. Add a `KLAUS3_WHITEBOX_SERVICE_URL` setting defaulting
to `KLAUS3_VISION_SERVICE_URL`; if we later split to `:8091`, Mac-side code does
not change.

### Model loading policy

P0 default:

1. Add gradient support for the existing OpenCLIP ViT-B/32 already loaded by
   `services/vision_service.py`.
2. Add lazy load for `google/siglip2-base-patch16-224` with `torch.float16` on
   CUDA. This should fit co-resident with the current qwen/gemma llama.cpp
   processes.

P1/P2 scheduled models:

- `google/siglip-so400m-patch14-384` or `google/siglip2-so400m-patch14-384`:
  load only when one llama.cpp surrogate is stopped.
- `OpenGVLab/InternVL3-1B-hf` or `OpenGVLab/InternVL2_5-1B`: first try
  extracting `vision_model`/`vision_tower` only; full 1B is too close to the
  remaining headroom.
- Qwen2.5/Qwen3/Gemma: only after a prototype can instantiate the vision tower
  without full LLM weights. Full BF16 models do not fit.

### HTTP/API surface

Implement in `services/vision_service.py` under the existing FastAPI app:

`GET /vit/health`

```json
{
  "ok": true,
  "device": "cuda",
  "loaded_models": ["openclip:ViT-B-32", "google/siglip2-base-patch16-224"],
  "cuda_memory": {"allocated_mb": 1234, "reserved_mb": 1450}
}
```

`POST /vit/load`

```json
{
  "model_id": "google/siglip2-base-patch16-224",
  "dtype": "float16",
  "device": "cuda",
  "keep_text_encoder": true
}
```

Returns loaded model id, embedding dimension, and CUDA memory. Also add
`POST /vit/unload` with `{ "model_id": "..." }`.

`POST /vit/embed_image`

- Multipart form: `image=<file>`, fields:
  - `model_id`
  - `layer`: `"pooled"` by default, later `"last_hidden"` / integer layer.
  - `pool`: `"cls"` / `"mean"` / `"projected"`.
  - `normalize`: bool.
- Response:

```json
{
  "model_id": "google/siglip2-base-patch16-224",
  "dim": 768,
  "embedding": [0.012, -0.031],
  "patch_grid": [14, 14],
  "layer": "pooled"
}
```

Do not return full patch tensors in JSON by default; it will be too large.

`POST /vit/score_decoy_direction`

- Multipart form: `image=<candidate png>`, optional `clean=<original png>`,
  fields `truth`, `decoy`, `model_id`, `objective`.
- For CLIP/SigLIP models:
  - `text_margin = sim(image, decoy_text) - sim(image, truth_text)`.
  - If clean image is supplied, `direction_projection =
    dot(normalize(img_candidate - img_clean), normalize(txt_decoy - txt_truth))`.
  - `away_from_clean = 1 - cos(img_candidate, img_clean)`.
- Response:

```json
{
  "model_id": "google/siglip2-base-patch16-224",
  "text_margin": 0.18,
  "direction_projection": 0.07,
  "away_from_clean": 0.11,
  "score": 0.25
}
```

For Qwen/Gemma/InternVL vision-only towers, return `away_from_clean` and pooled
feature deltas, but mark `text_margin` / `direction_projection` unavailable
unless a learned probe or compatible text projection exists.

`POST /vit/grad_region`

- Multipart form: `image=<candidate png>`, optional `clean=<original png>`,
  fields:
  - `model_id`
  - `truth`
  - `decoy`
  - `region_json`: `[x0, y0, x1, y1]` in original image pixels.
  - `objective`: `"increase_decoy_margin"` for CLIP/SigLIP P0.
  - `return_heatmap`: bool.
- Service behavior:
  - freeze model weights (`requires_grad_(False)`);
  - set input pixel tensor `requires_grad_(True)`;
  - compute scalar objective;
  - backprop once;
  - crop gradient to `region_json`;
  - return summary stats and optionally a small PNG heatmap.
- Response:

```json
{
  "model_id": "google/siglip2-base-patch16-224",
  "loss": -0.25,
  "grad_l2": 3.42,
  "grad_abs_mean": 0.0041,
  "region": [120, 700, 420, 760],
  "heatmap_png_b64": "..."
}
```

### Code integration points

Current flow in `src/veil_pgd/pipeline.py`:

```text
image + truth
-> build_decoy_pool(...)
-> TierA.search(...)      # llama.cpp label-distance optimizer
-> TierB.validate(...)    # OpenRouter validation
-> save_result(...)
```

Recommended white-box flow:

```text
image + truth
-> build_decoy_pool(...)          # reuse
-> WhiteBoxTier.search(...)       # new: ViT score/grad optimizer
-> optional TierA rescore/validate # reuse llama labels as sanity check, not primary optimizer
-> TierB.validate(...)            # reuse unchanged
-> save_result(...)               # reuse unchanged
```

What to reuse:

- `render/`: keep as final source of truth. Do not replace Pillow rendering.
- `optimizer/search_space.py`: reuse `RenderSpec`, positions, colors, mutations.
- `decoy/`: reuse decoy strings and CLIP reachability for the initial pool.
- `robustness/scraper_sim`: continue scoring JPEG Q85 + blur probes.
- `stealth/`: keep hard gates and LPIPS delegation.
- `fitness/embed` and `fitness/semantic`: keep for label-distance eval and TierB.
- `optimizer/tier_b.py`: unchanged paid validation.
- `eval/harness.py`: reuse, but fix reporting later so frontier summaries do not
  hide black-box failure behind max-over-surrogates.
- `io/artifacts.py`: reuse manifests, add `whitebox_scores` inside `notes`.

New modules:

- `src/veil_pgd/targets/whitebox.py`
  - HTTP client for `/vit/embed_image`, `/vit/score_decoy_direction`,
    `/vit/grad_region`.
- `src/veil_pgd/fitness/vision.py`
  - local scalar combiner for `text_margin`, `direction_projection`,
    `away_from_clean`, and stealth penalty.
- `src/veil_pgd/optimizer/whitebox.py`
  - `WhiteBoxTier`, returning normal `Candidate` objects.
- `services/vision_service.py`
  - add model registry/lazy loader and `/vit/*` endpoints.
- `config.py`
  - add:
    - `klaus3_whitebox_service_url`
    - `whitebox_models`
    - `whitebox_default_model`
    - `whitebox_top_k`
    - `optimizer_strategy`: `"label" | "whitebox" | "hybrid"`
- `pipeline.py`
  - branch between `TierA` and `WhiteBoxTier` based on settings/CLI.
- `cli.py`
  - add `--optimizer label|whitebox|hybrid` and maybe `--whitebox-model`.

Candidate compatibility:

- For minimal changes, `WhiteBoxTier` can fill `Candidate.surrogate_fitness`
  with the white-box scalar and put details in `Candidate.notes["whitebox"]`.
- Cleaner later: add `whitebox_fitness: float = 0.0` to `Candidate`, while still
  ranking by `surrogate_fitness` for backward compatibility.

Gradient use:

- P0: expose and verify gradients; use the scalar score for candidate ranking.
- P1: use gradients only for continuous knobs: alpha, RGB/brightness offset, and
  possibly a soft region mask. Glyph choice, text string, font size, repetition,
  and position remain discrete; use ES/CMA/CEM for those.

## 4. Risks / where uncertain

- **ViT displacement may not predict wrong captions.** CLIP/SigLIP text margins
  are a plausible proxy, not proof. Decoder-level validation through
  `TierA`/`TierB` remains mandatory.
- **Transfer to GPT/Gemini is speculative.** Training only on OSS vision encoders
  may produce overlays that move embeddings without changing closed-model
  captions. The whole payoff must be measured, not assumed.
- **Vision-only VLM towers do not automatically define decoy text directions.**
  Qwen/Gemma/InternVL visual activations are meant to feed a projector/LLM. A
  decoy direction is native for CLIP/SigLIP; for VLM towers it needs either
  full multimodal projection, a learned probe, or a proxy objective. Treat that
  part as speculative until implemented.
- **VRAM estimates are weight-only unless measured.** Input-gradient calls store
  activations. SO400M and 896px Gemma-style towers may OOM even if weights appear
  to fit.
- **Separate service process may OOM from CUDA context overhead.** Reuse `:8090`
  first; only split to `:8091` if stability beats memory cost.
- **Current long-running sweeps and frontier reporting can mislead.** Existing
  sweep summary uses max per-model distance in places; for transfer evaluation,
  report frontier targets separately from local surrogates.
- **klaus-3 live GPU state was not revalidated in this pass.** BatchMode SSH
  was denied, so the memory numbers rely on `PROJECT_MEMORY.md` and should be
  rechecked with `nvidia-smi` before loading SO400M/InternVL/Qwen.

## 5. First measurable milestone

Ship P0: a working white-box slice on the existing hardware.

Definition of done:

1. `services/vision_service.py` on klaus-3 exposes:
   - `GET /vit/health`
   - `POST /vit/embed_image`
   - `POST /vit/score_decoy_direction`
   - `POST /vit/grad_region`
2. With qwen/gemma llama.cpp still resident, `google/siglip2-base-patch16-224`
   loads in the same `:8090` process without exceeding about 7.5 GB total VRAM
   on `nvidia-smi`.
3. A Mac-side client in `src/veil_pgd/targets/whitebox.py` can score one
   original/candidate pair and receive a nonzero region gradient.
4. `veil-pgd protect examples/testset/04_00.jpg --truth church --optimizer whitebox --skip-blackbox`
   writes a protected image and manifest with `notes.whitebox` scores.
5. The generated candidate still goes through the existing strict stealth gate.

Rough solo-dev build plan:

### P0: minimal white-box slice (2-3 days)

- Extend `:8090` with `/vit/*` endpoints for existing ViT-B/32 and
  `google/siglip2-base-patch16-224`.
- Add `WhiteBoxClient`.
- Add `WhiteBoxTier` that does grid scoring only, no RL/ES yet.
- Wire `--optimizer whitebox`.
- Add one offline fake-client unit test plus one klaus-3 manual smoke.

### P1: ES/RL-style optimization loop (4-6 days)

- Implement CEM/CMA-style outer loop over `RenderSpec` discrete/mixed knobs:
  text, position, font size, repetition, alpha, color strategy.
- Add optional gradient-assisted local refinement for alpha/color inside a
  fixed rendered text region.
- Batch `/vit/score_decoy_direction` requests to reduce HTTP overhead.
- Add hybrid validation: top 16 white-box candidates -> small llama.cpp label
  rescore -> top K to TierB.
- Run surrogate-only sweep on `examples/testset.csv` and compare against current
  TierA picks.

### P2: ensemble + transfer eval (5-8 days)

- Add lazy scheduled loading for one heavier model at a time:
  `google/siglip-so400m-patch14-384` or `google/siglip2-so400m-patch14-384`;
  then InternVL vision-only if extraction is tractable.
- Add ensemble scalar: mean/min of normalized white-box scores across models.
- Measure strict/medium/loose frontiers with black-box targets reported
  separately: `openai/gpt-5.5` and `google/gemini-3.5-flash`.
- Only if P2 shows positive transfer, spend time on Qwen/Gemma vision-tower
  extraction or cloud runs.
