# Training Data Protection — White-box ViT Pivot Plan (synthesized + validated)

Source: 3 Codex research agents (research/agent1.md mechanics, agent2.md transfer,
agent3.md engineering) + independent validation against primary sources.

## Validated core findings
- **Embedding-space objective is a real, literature-backed signal.** "Reading Between
  the Pixels" (arXiv:2604.12371) shows multimodal embedding distance predicts typographic
  attack success with r = -0.71 to -0.93 across GPT-4o/Claude/Mistral/Qwen3-VL. This
  validates optimizing against ViT/CLIP embeddings instead of the saturated decoder label.
- **Ensemble-of-CLIP improves OSS->closed transfer** (Hu et al. 2505.01050: 3 encoders ->
  GPT-4o 85%, 8 encoders -> 94% at eps=16/255). BUT that is norm-bounded PIXEL perturbation,
  not faint text — treat as the ceiling of a different regime.
- **Hard truth about GPT-class:** typographic image attacks are ~5x weaker than raw text on
  GPT-4o and ~2x on Claude; GPT-4o stays ~7-8% ASR even at readable 20px. Frontier models
  have modality-aware safety/OCR handling. Faint text is a weak lever specifically on
  gpt-5.5; Gemini and the broad OSS auto-captioner field are softer.
- **Strategic reframe:** the stated goal is poisoning training runs built on VLM/classifier
  auto-captions. Bulk auto-captioning uses OPEN/cheap models (CLIP, BLIP, LLaVA, Qwen-VL),
  NOT gpt-5.5. High OSS-ensemble transfer is worth more to the actual goal than beating gpt-5.5.

## Consensus recommendation (all 3 agents independently agreed)
1. Do NOT do "ViT-displacement-only" and do NOT start with PPO/REINFORCE.
2. Add an **ensemble encoder feature objective** (CLIP + SigLIP) as a new scorer, keep the
   decoder label + Tier B OpenRouter as the ground-truth judge.
3. Make **attack strength an explicit search dimension** (this fixes the saturation bug that
   made strict/medium/loose identical).
4. Optimizer = **hybrid**: discrete outer loop (word/font/position via CEM/CMA-ES) + optional
   differentiable inner loop (alpha/color/subpixel offset) backpropped through the encoder.
5. Objective = **contrastive margin** sim(img,decoy) - sim(img,truth) across an encoder
   ensemble, aggregated with soft-min (fool all), + stealth penalty + EOT robustness.

## Engineering shape (agent3)
- White-box work runs on **klaus-3 in PyTorch**, extending the existing `:8090` FastAPI vision
  service with `/vit/*` endpoints. Mac stays torch-free orchestrator.
- P0 model: existing OpenCLIP ViT-B/32 (smoke), then `google/siglip2-base-patch16-224`
  (~0.7GB fp16, co-resident with current 6.1/8GB stack).
- P1/P2: lazy-load one heavier encoder at a time (SigLIP2-SO400M, InternVL vision tower),
  freeing a llama.cpp surrogate when needed. Full Qwen/Gemma VLMs do NOT fit on 8GB.
- New endpoints: `/vit/health`, `/vit/embed_image`, `/vit/score_decoy_direction`,
  `/vit/grad_region`.
- New modules: `targets/whitebox.py`, `fitness/vision.py`, `optimizer/whitebox.py`; config
  gains `optimizer_strategy = label|whitebox|hybrid`; `pipeline.py` branches on it. Reuse
  render/, stealth/, decoy/, robustness/, fitness/embed, tier_b, eval, io unchanged.

## Phased build
- **P0 (2-3 d):** `/vit/*` endpoints + `WhiteBoxClient` + grid-only `WhiteBoxTier`;
  `--optimizer whitebox`. DoD: one image scored, nonzero region gradient, manifest has
  `notes.whitebox`, passes strict gate.
- **P1 (4-6 d):** CEM/CMA outer loop over RenderSpec + gradient inner refine on alpha/color;
  hybrid validation (top whitebox -> llama rescore -> Tier B). Compare vs current TierA.
- **P2 (5-8 d):** 2-3 encoder ensemble (sequential load) + strength ladder + black-box
  frontier eval reporting gpt-5.5 and gemini-3.5-flash SEPARATELY (not max-over-surrogates).

## Kill/continue gate (agent2's decision rule)
On the 40-image Imagenette set at medium/loose strength: if the encoder ensemble cannot reach
~20% black-box success@0.5 on the frontier targets, the white-box pivot is not carrying the
product -> either accept visible instruction-like overlays, put frontier models in the loop,
or reject the pivot. Also require: selected candidates differ across strict/medium/loose for
>=50% of images (proves the saturation bug is fixed), and hybrid score Spearman >=0.4 with
decoded label-distance.
