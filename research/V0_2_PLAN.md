# v0.2 Plan — Honest transfer measurement + feature-tower steering + encoder tiers

Status: in progress (2026-07-07). Synthesis over the three HF scouts (`scout_A/B/C`,
`scout_consolidated.md`) weighted by our own P2 results (`v2_pareto_findings.md`) and the
noise-control result (our attack 44% vs random noise ~0% at matched SSIM 0.94).

## 0. TL;DR
v0.1 proved: (a) real modern-LLM towers help transfer, but only in the low-eps /
no-perceptual-throttle regime (eps6 plain: 14 vs 8 frontier flips); (b) the LPIPS+DCT
perceptual budget buys genuine imperceptibility (SSIM ~0.957) at reduced transfer;
(c) the effect is real — matched-budget random noise flips ~0/32 vs our 14/32.
v0.2 does NOT just bolt on towers. It first fixes measurement so "transfer" means
something, adds feature-tower *steering*, then adds encoders in value-ordered tiers,
each gated by a differentiability probe + an ablation that must beat the current set.

## 1. Why more encoders (mechanism, not vibes)
A pixel perturbation transfers to an unseen model when it moves features along
directions shared across architectures, not idiosyncratic to the train set. Adding an
encoder helps ONLY if it contributes a *new* shared direction (novel inductive bias /
objective / data), not a near-clone. Selection priority:
1. Target proximity — real VLM vision towers > SigLIP2 lineage > generic ViTs.
2. Contrastive (has text tower) — enables targeted decoy steering, the biggest lever.
3. Architectural/objective novelty vs the current 17.
4. Cheap, clean, differentiable load; grad probe passes.

## 2. Measurement fixes FIRST (gate everything else)
- Held-out set is currently ALL CLIP-family -> cannot see cross-architecture transfer.
- n=16 is directional; flip metric over-counts (empty clean labels, synonym pairs).

Tasks (must land before adding towers):
- M1. Diversify held-out: >=1 real VLM tower + >=1 novel family in held-out, keep one
  CLIP-family anchor. Held-out must contain a family the train set never sees.
- M2. n=60 images, fixed seed, stratified across Imagenette classes.
- M3. Frontier eval with bootstrap 95% CIs; add an open captioner (Qwen3-VL) on
  the GPU host as a free high-signal transfer proxy so we don't pay OpenRouter per knob.
- M4. Feature-tower decoy target: give each feature (no-text) tower a decoy-class mean
  feature target so it *steers* toward the decoy instead of just repelling off-manifold.
  Unlocks a real flip metric for feature-only held-out towers too.
- M5. Fix flip metric: ignore empty/failed labels; treat near-synonyms as non-flips
  (distance-threshold + guard). Bake the random-noise control in as a permanent baseline.

## 3. Encoder add tiers (each = load + probe + ablation gate)
KEEP-gate: with the tower in TRAIN, held-out AND frontier flips must be >= current set
at matched eps/steps/perceptual on the n=60 harness. Otherwise drop it.

### Tier 1 (highest value, cheapest load)
- siglip2-giant-opt-patch16-384 (contrastive; largest public SigLIP2, VLM-init lineage)
- metaclip-2-worldwide-giant-378 (contrastive; newest Meta, 901k multiling vocab)
- Qwen3-VL-8B vision (VLM tower + M4 target; best open frontier-captioner proxy)
- nvidia/C-RADIOv3-H (agglomerative; distills CLIP+SigLIP2+DINOv2+SAM -> max diversity)

### Tier 2 (after Tier 1 gate)
Pixtral NaViT (Ministral-3), DINOv3-H+, SigLIP2-SO400M-NaFlex (var-res), Gemma-4 unified
encoder-free vision, SAM2-Hiera-L.

### Tier 3 (only if paying off)
PE-Core-G14-448, GLM-4.6V-Flash vision, Molmo OLMo ViT, V-JEPA2-g, Llama-4-Scout vision,
MetaCLIP-2-worldwide-huge, AIMv2-3B-448.

### SKIP (dedup with current set)
Phi-4-MM, Qwen2.5-VL, Gemma-3, DeepSeek-VL2, GLM-4V-9b, Kimi-VL(=MoonViT), Ovis2(=AIMv2),
Idefics3/SmolVLM2/Aria/NVILA(SigLIP), InternVL3.5(=InternViT), EVA-CLIP-8B, DFN-H-224,
I-JEPA, MobileCLIP2, OpenVision.

## 4. Differentiability probe protocol (per new tower)
Reuse `ensemble/towers/probe.py`: load fp16/bf16, freeze params, x=rand(1,3,H,W,
requires_grad=True), forward to pooled feature f, g=autograd.grad(f.float().pow(2).sum(),x)
must be finite/nonzero/right-shape; confirm resize/patchify/merge is pure torch; record
VRAM + fwd/bwd latency.

## 5. Codebase changes
- encoders.py: v0.2 TRAIN/HELDOUT split (cross-arch held-out); add transformers-VLM loader
  path (Qwen3-VL/GLM/Pixtral/Gemma-4) parallel to load_custom_tower; new OPENCLIP rows.
- New ensemble/targets.py: precompute per-encoder decoy-class + truth-class mean features
  from exemplar images (M4).
- loss.py: feature-tower loss = w_t*[cos(f,f_decoy) - cos(f,f_truth)] + w_r*[-cos(f,f_clean)]
  when a target exists, else fall back to repel-only.
- run_attack.py: --train v3/v0.2, n=60 default, feature-tower flip metric, bootstrap CIs,
  optional open-captioner transfer scoring, permanent random-noise control row.

## 6. Compute plan (GPU host)
- GPU host: single RTX PRO 6000 Blackwell, 96GB, CUDA 13, sm_120. Replaces the DGX Sparks.
- venv at ~/workspace/veil-pgd/.venv (torch 2.12.1+cu130). HF cache at ~/workspace/hf-cache
  (transferred from spark1 over LAN). 96GB VRAM => full ensemble resident, no rotation.
- Sequential backprop across towers so peak VRAM = largest single tower + activations.

## 7. Milestones / exit criteria
- v0.2.0 (measurement): diversified held-out + n=60 baselines + finished grid with CIs +
  M4 steering live + fixed flip metric + noise control baked in. Exit: state transfer with
  error bars on a cross-architecture held-out.
- v0.2.1 (Tier 1): 4 towers probed + gated. Exit: >=+5pp frontier or >=+5pp cross-arch
  held-out over v0.1 best at matched stealth, else drop the ones that don't earn a slot.
- v0.2.2 (Tier 2 + novel surfaces), v0.2.3 (Tier 3, optional).
- Every kept tower gets a probe result + ablation row in `v0_2_findings.md`.

## 8. Risks
- Diminishing returns past saturation (seen in v0.1) -> the KEEP-gate removes freeloaders.
- Load fragility (trust_remote_code, var-len backward, encoder-free) -> probe before sweep,
  vendor minimal modeling code under ensemble/towers/ like MiniMax-M3.
- Frontier eval cost on n=60 x cells -> Qwen3-VL open captioner as primary signal; frontier
  only on finalists.
