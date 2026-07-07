# v2 P2 Pareto sweep — results (2026-07-07)

16 Imagenette images, 120 steps, subset=6, grad_norm ON, max_per_family=2, min_feature=1.
Two tower sets: `ablation` (8 contrastive + AIMv2 + DINOv2) vs `v2` (= ablation + MoonViT
+ InternViT + MiniMax-M3 modern-LLM towers). eps ∈ {6,8}. perceptual = LPIPS(w0.3,τ0.08)
+ DCT(keep0.6). Frontier = gpt-5.5 + gemini-3.5-flash flips /32 (16 imgs × 2), post-JPEG Q85.
(`v2 eps8 perc` cell not run — GPUs were reclaimed mid-run.)

## Ranked by frontier transfer
| rank | cell | frontier /32 | open heldout /64 | SSIM | LPIPS | PSNR |
|------|------|-------------|------------------|------|-------|------|
| 1 | v2 eps6 plain       | 14 (44%) | 21 | 0.939 | 0.125 | 33.8 |
| 2 | ablation eps8 plain | 13 (41%) | 31 | 0.904 | 0.178 | 31.5 |
| 3 | ablation eps8 perc  | 13 (41%) | 21 | 0.932 | 0.036 | 33.1 |
| 4 | v2 eps8 plain       | 12 (38%) | 26 | 0.906 | 0.176 | 31.5 |
| 5 | ablation eps6 perc  |  9 (28%) | 16 | 0.956 | 0.026 | 35.4 |
| 6 | v2 eps6 perc        |  9 (28%) | 15 | 0.957 | 0.025 | 35.4 |
| 7 | ablation eps6 plain |  8 (25%) | 22 | 0.938 | 0.126 | 33.8 |

## Matched-config effect of the 3 modern-LLM towers (v2 vs ablation)
- eps6 plain:  **14 vs 8**  → +6 frontier flips (modern towers clearly help at low-eps plain)
- eps6 perc:    9 vs 9     → tie
- eps8 plain:  12 vs 13    → −1 (noise / slight loss)
So the modern-tower benefit is concentrated at the low-eps, no-perceptual-throttle regime.
At higher eps or under the LPIPS/DCT throttle the extra towers don't add (budget is spent
on stealth or the contrastive attack already saturates transfer).

## Stealth vs v1
- v1 baseline (eps16): ~52% combined frontier but SSIM ~0.87 / LPIPS 0.23 / 26 dB — visibly noisy.
- v2 perceptual cells: SSIM ~0.957 / LPIPS ~0.025 / 35 dB (genuinely imperceptible) at 28% frontier
  + ~24% open transfer. This is the invisible regime v1 could not reach.
- v2 eps6 plain: 44% frontier at SSIM 0.939 — near v1's transfer but materially stealthier.

## Takeaways / decisions
1. **Modern-LLM towers validated** for the low-eps/plain regime (near-2x frontier at eps6).
   Keep them in the v2 set; they matter most exactly where the attack isn't saturated.
2. **Perceptual budget delivers true imperceptibility** at a real but reduced transfer — this is
   the deployable-stealth Pareto arm.
3. Caveats: n=16 (directional). Next: rerun `v2 eps8 perc`, add an eps4 row, scale to 60 imgs,
   and consider a mid setting (eps6 + lighter perceptual, e.g. τ0.05/dct0.75) to chase the
   knee between v2-eps6-plain (44%@0.939) and the perc cells (28%@0.957).
