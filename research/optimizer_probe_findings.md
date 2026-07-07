# Optimizer probe — the go/no-go for the vision-tower ensemble

Date: 2026-07-06. Encoder: OpenCLIP ViT-B/32 (white-box, klaus-3). 6 imagenette
images, 80-step L∞ PGD (eps=16/255), two confinement modes. Raw:
`research/optimizer_probe.json`. Scraper sim = JPEG Q85 + light blur.

## Result

| mode | mean margin push | push surviving JPEG | mean PSNR | local flip (post-JPEG) | frontier (post-JPEG) |
|------|------------------|---------------------|-----------|------------------------|----------------------|
| box (unconstrained pixels in a region) | **+0.467** | **+0.016** | 34.3 dB | 2/6 (noise, not us) | gpt-5.5 0/3, gemini 0/3 |
| mask (confined to decoy glyph pixels)  | +0.029 | −0.002 | 46.4 dB | 2/6 (noise) | gpt-5.5 0/3, gemini 0/3 |

## What this means

1. **Optimization drives the white box hard.** Unconstrained PGD flips the
   encoder's own preference from truth to decoy (margin −0.20 → +0.28 avg). The
   gradient path and the whole white-box rig are solid. This is real.

2. **JPEG obliterates it.** +0.467 collapses to +0.016 after Q85 recompression.
   Classic adversarial fragility. Fixable in principle with EOT (JPEG/resize in
   the optimization loop), but the *current* attack does not survive a scraper.

3. **Text-shaping kills the lever even before JPEG (+0.029).** Two independent
   smokes now agree: a text-constrained perturbation is far too few degrees of
   freedom. **The "hidden text" framing is dead.** Any working attack here is
   near-imperceptible *pixel* perturbation (Nightshade/Glaze family), not text.

4. **Zero frontier transfer, even white-box-optimized, even before JPEG.** A
   perturbation that fully flips ViT-B/32 does nothing to gpt-5.5 or gemini. The
   2/6 "local flips" are qwen noise (identical across box vs mask despite 15×
   different margins), not caused by the attack.

## Implication for the "10 vision towers" idea

An ensemble fixes **transfer to unseen encoders** — it does NOT fix JPEG
fragility (need EOT) and does NOT make text a viable channel. It is also very
unlikely to crack closed frontier models: if a full white-box flip of one
encoder transfers 0/3, averaging more open encoders won't reach GPT/Gemini,
which are trained/hardened differently.

Where the ensemble DOES make sense: the real threat model is **open
auto-captioners** (CLIP/BLIP/LLaVA/Qwen-VL/InternVL), and CLIP-family transfer
among *open* models is well documented. So the honest product is:

> Imperceptible, **JPEG-robust (EOT)** pixel perturbation trained on an
> **ensemble of open vision encoders**, targeting open captioners. Frontier
> (gpt-5.5/gemini) will mostly resist; that's expected and fine if the goal is
> poisoning bulk open-model captioning.

Not: "hidden text that fools ChatGPT." That is not supported by any measurement
we've taken.
