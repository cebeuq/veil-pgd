# P0 A/B — legacy v1 vs v2 P0 levers (2026-07-06)

All runs: eps=12/255, 150 steps, subset=4, ablation train set (8 contrastive + AIMv2 + DINOv2),
12 Imagenette images. Contrastive "flip" = decoy beats truth in text-margin AFTER JPEG Q85.
Frontier = gpt-5.5 / gemini-3.5-flash on a 6-image subset (never in ensemble), post-JPEG.

| Config | train flip | heldout flip | gpt-5.5 (6) | gemini (6) | PSNR | LPIPS |
|--------|-----------|--------------|-------------|------------|------|-------|
| **legacy (v1 exact)** | 96/96 | 32/48 | 2/6 | 3/6 | 28.5 | 0.233 |
| **grad-norm + family-cap** | 96/96 | 31/48 | 1/6 | 3/6 | 28.5 | 0.232 |
| **grad-norm + VMI + min_feature=1** | 73/96 | 24/48 | 0/6 | 3/6 | 28.3 | 0.236 |

## Read
- **No regression from grad-norm + family-cap.** Matches legacy on train (96/96), held-out (31 vs 32),
  frontier within noise. Safe to keep on by default.
- **VMI + min_feature=1 HURT at eps=12.** Forcing a text-less feature tower into every 4-encoder step
  (min_feature=1) spends step budget on untargeted repel instead of the contrastive decoy pull that the
  margin metric measures; VMI's neighborhood averaging further softens the already-saturated signal.
  Train flip dropped 96→73, frontier gpt 2→0.
- **Key caveat — eps=12 is already saturated** (legacy hits 96/96 in-ensemble). P0 levers were designed
  for the LOW-eps / imperceptible regime where gradient allocation and transfer actually bind, and for
  feature-tower-driven FRONTIER gains that a 6-image frontier sample can't resolve. This A/B confirms
  correctness + no-regression, NOT the win condition.

## Decisions
1. Default ON: `grad_norm=True`, `max_per_family=2`. Default OFF at high eps: `min_feature`, high `vmi_n`.
2. Evaluate VMI and min_feature in the **P2 low-eps sweep** (eps ∈ {4,6,8}) with **frontier eval on the
   full set**, not the saturated eps=12 point. That's where per-encoder-normalized feature-tower gradients
   and variance-tuned momentum are expected to pay off.
3. Perceptual (LPIPS τ + DCT) already gets PSNR 30.6 / LPIPS 0.057 in smoke vs 28.5 / 0.233 here — the
   stealth lever works; wire it into the sweep axis.
