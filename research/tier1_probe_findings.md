# Tier-1 tower differentiability probes (RTX PRO 6000, 2026-07-08)

All four researched Tier-1 candidates load and pass the gradient-to-pixels probe on
GPU host (RTX PRO 6000, CUDA 13, torch 2.12.1+cu130). Probe = load frozen, forward a
random [0,1] image, `autograd.grad(feat.pow(2).sum(), x)` finite and nonzero.

| tower | kind | feat dim | dtype | VRAM | grad | role |
|-------|------|----------|-------|------|------|------|
| SigLIP2-giant (`ViT-gopt-16-SigLIP2-384`/webli) | contrastive (text tower) | 1536 | fp16 | 3.8 GB | ✓ | ATTACK |
| MetaCLIP2-H-worldwide-378 (`ViT-H-14-worldwide-378`/metaclip2_worldwide) | contrastive (text tower) | 1024 | fp16 | 3.8 GB | ✓ | ATTACK |
| Qwen3-VL-8B vision (`Qwen3VLVisionModel`) | feature (VLM tower) | 1152 | bf16 | 1.2 GB | ✓ | HELD-OUT judge |
| C-RADIOv3-H (`nvidia/C-RADIOv3-H`) | feature (agglomerative) | 3840 | fp32 | 2.7 GB | ✓ | HELD-OUT judge |

Notes:
- SigLIP2-giant & MetaCLIP2-H use the standard open_clip path (both were in
  `open_clip.list_pretrained()`), so they plug in as contrastive encoders with a native
  text tower for targeted decoy steering. MetaCLIP-2 *giant* (ViT-bigG) also exists but its
  download kept stalling; the H-worldwide variant is lighter (~1.9GB fp16) and still the new
  multilingual MetaCLIP-2 family — chosen for cost/value.
- Qwen3-VL vision needs a hand-written loader (`towers/qwen3vl_loader.py`): the ViT consumes
  pre-patchified `hidden_states` + `grid_thw`, so we reproduce the Qwen patchify in pure
  torch (grad flows to pixels). hidden_size=1152, patch16, temporal2, merge2.
- C-RADIOv3-H needs `trust_remote_code` and must run in **float32** (its input conditioner /
  adaptor Linear layers keep fp32 buffers; fp16 → dtype-mismatch). Loader: `towers/cradio_loader.py`.

Role rationale (v0.2.1 split):
- Contrastive giants → ATTACK: they add targeted steering capacity in the SigLIP2/MetaCLIP2
  lineages most open VLMs initialize from.
- Qwen3-VL + C-RADIO → HELD-OUT judges: both are architecturally distinct from the attack set
  (a real VLM captioner tower, and an agglomerative CLIP+SigLIP+DINOv2+SAM distillation), so
  they measure genuine cross-architecture transfer. Reserving them as judges costs the attack
  nothing because they are NEW (not previously in the ensemble).
