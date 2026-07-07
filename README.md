---
license: other
license_name: polyform-noncommercial-1.0.0
license_link: https://polyformproject.org/licenses/noncommercial/1.0.0
tags:
  - training-data-protection
  - opt-out
  - protective-perturbations
  - adversarial-examples
  - vision-language-models
  - clip
  - image-protection
  - anti-scraping
  - data-poisoning
  - pgd
pretty_name: VEIL-PGD
---

# VEIL-PGD: Vision-Encoder Imperceptible Layer

*A research preview (v0.1) of an image-side protection method against unauthorized
vision and vision-language training-data ingestion.*

## Abstract

Public images are routinely collected into web-scale datasets and used to train
vision and vision-language models without a reliable practical opt-out. We present
**VEIL-PGD** (Vision-Encoder Imperceptible Layer), a creator-controlled, image-side
defense that applies a low-visibility adversarial perturbation to an image before
publication so that the
derived supervision an ingestion pipeline extracts from it — captions, tags,
retrieval embeddings, synthetic labels — becomes semantically displaced from the
image's true content. The method is an Expectation-over-Transformation (EOT)–hardened,
ensemble, momentum-PGD perturbation optimized against a diverse set of public vision
encoders, including contrastive CLIP-family models, self-/auto-supervised feature
towers, and the vision towers of recent open vision-language models. On a preliminary
16-image benchmark, the perturbation causes frontier captioners (GPT-5.5, Gemini 3.5
Flash) to prefer a decoy label over the true label in up to 44% of trials after JPEG
recompression, while a perceptually constrained variant reaches SSIM 0.957 / LPIPS
0.025. This is arms-race *mitigation*, not a permanent or universal guarantee; results
are early and reported as a research signal. This repository releases the method and
code; there are no trained weights.

## 1. Introduction and motivation

For many public images there is no dependable way to opt out of dataset collection.
Platform controls are uneven, scraper behavior is opaque, and once an image has
propagated through mirrors, indexes, reposts, and data brokers, policy-level signals
are difficult to enforce. VEIL-PGD treats protection as something the
image itself can carry: a perturbation, applied by the creator prior to publication,
that degrades the image's usefulness as training data while preserving normal human
viewing. It is a harm-reduction layer, not a replacement for consent or legal opt-out.

## 2. Threat model

- **Defender.** The image owner, who can modify an image once before publishing and
  has no control over downstream pipelines.
- **Adversary.** An automated ingestion pipeline that derives weak supervision from
  images at scale — auto-captioning and tagging, CLIP-style embedding/retrieval
  filtering, VLM-based synthetic labeling, aesthetic/safety scoring — and trains on the
  resulting image–text pairs or labels.
- **Adversary capabilities assumed.** Standard preprocessing (JPEG recompression,
  resize, crop, mild blur). We do **not** assume a purification/denoising defense or
  adversarially robust encoders; see Limitations.
- **Success criterion.** The supervision derived from the protected image is
  semantically displaced from ground truth (e.g. the assigned caption/label describes a
  decoy class), so the (image, label) pair is misleading rather than clean.

## 3. Method

`v0.1` releases the **ensemble PGD attack** as a method-and-code repository. The
"model" is an optimization procedure over off-the-shelf public vision encoders; no
weights are trained or distributed.

### 3.1 Encoder ensemble

The perturbation is optimized against 17 public vision encoders, partitioned into a
training set (used to compute the perturbation) and a held-out set (used only to
measure transfer):

- **Contrastive CLIP-family** (with text towers): OpenAI CLIP, LAION CLIP-H/bigG,
  EVA02, SigLIP / SigLIP2, MetaCLIP, DFN, and a ConvNeXt CNN.
- **Self-/auto-supervised feature towers** (no text tower): AIMv2, DINOv2.
- **Modern VLM vision towers** (no text tower): MoonViT (Kimi), InternViT (InternVL),
  and the MiniMax-M3 vision tower, integrated via hand-written differentiable loaders.

### 3.2 Objective

Let \(f\) be the L2-normalized embedding of the perturbed image, \(f_{\text{clean}}\)
its clean embedding, and \(e_{\text{truth}}, e_{\text{decoy}}\) the text embeddings of
the true and decoy labels. For a contrastive encoder, the per-encoder loss combines a
**targeted** term (pull the image toward the decoy and away from the truth) and an
**untargeted repel** term (push the image off its clean representation), weighted by
\(w_t\) and \(w_r\):

$$
\mathcal{L} = w_t \underbrace{\big[\cos(f, e_{\text{decoy}}) - \cos(f, e_{\text{truth}})\big]}_{\text{targeted decoy steering}} + w_r \underbrace{\big[-\cos(f, f_{\text{clean}})\big]}_{\text{untargeted repel}}
$$

Feature-only towers (which have no text tower) contribute the untargeted repel term
only. The image is thereby pushed away from its true class and toward a decoy class in
contrastive space, and off its clean representation in feature space.

### 3.3 EOT robustness

Each optimization step averages gradients over Expectation-over-Transformation draws —
JPEG (via a straight-through estimator), Gaussian blur, resize, and crop — so the
perturbation survives the recompression and rescaling that destroy naive PGD.

### 3.4 Transfer levers

To avoid overfitting to any single encoder family, the attack applies per-encoder
unit-L2 gradient aggregation, stratified family-aware subset sampling (no PGD step is
dominated by near-clone architectures), and optional variance-tuned momentum (VMI).

### 3.5 Perceptual budget

An optional LPIPS penalty with a hard LPIPS projection and a DCT low-pass mask trade
transfer strength for lower visual salience, yielding a genuinely imperceptible regime.

## 4. Experimental setup

- **Data.** 16 Imagenette images (preliminary benchmark).
- **Optimization.** 120 PGD steps, subset size 6, gradient normalization on,
  `max_per_family = 2`, `min_feature = 1`.
- **Post-processing.** Adversarial images are JPEG Q85–recompressed before evaluation.
- **Frontier judges.** GPT-5.5 and Gemini 3.5 Flash caption the recompressed image; a
  *flip* is counted when the decoy label beats the truth. Frontier counts are over 32
  trials (16 images × 2 judges).
- **Metrics.** Flip rate (efficacy); SSIM, LPIPS, PSNR, and ΔE2000 (stealth); decoy-vs-
  truth margin on held-out encoders (open-model transfer).
- **Hardware.** Developed on NVIDIA DGX Spark. A reduced contrastive-only configuration
  fits smaller GPUs; the full ensemble requires more memory.

## 5. Results

Results are **preliminary (n = 16)** and should be read as a research signal, not a
guarantee.

| Configuration | Frontier flips | Open held-out /64 | SSIM | LPIPS | PSNR |
|---|---|---|---|---|---|
| ε = 6, plain (max transfer) | 14 / 32 (44%) | 21 | 0.939 | 0.125 | 33.8 dB |
| ε = 6, perceptual (max stealth) | 9 / 32 (28%) | 15 | **0.957** | **0.025** | **35.4 dB** |
| Early visible-noise baseline, ε = 16 | ~52% | — | 0.87 | 0.23 | 26 dB (visibly noisy) |

**Findings.** The perceptual regime attains substantially better stealth than the early
visible-noise baseline (SSIM 0.957 vs 0.87; LPIPS 0.025 vs 0.23) at reduced transfer. In
an ablation, adding the three modern VLM vision towers nearly doubled frontier flips in
the low-epsilon plain setting (14 vs 8), indicating that VLM-tower diversity matters most
where the attack is not already saturated. A larger 60-image re-run with confidence
intervals and a more architecturally diverse held-out set is future work (§8).

Clean image (left) versus protected image (right):

![clean vs protected comparison](assets/compare_clean_vs_adv.png)

A full 16-image before/after grid is provided in
[`assets/grid_before_after_16.png`](assets/grid_before_after_16.png).

## 6. Limitations

- **Not a permanent opt-out.** Aggressive downscaling, denoising, adversarial
  purification, heavy recompression, or future adversarially robust training pipelines
  can reduce or remove the perturbation.
- **Transfer is imperfect.** The perturbation is optimized on public encoders and only
  partially transfers to closed or evolving production systems.
- **Pipeline-dependent.** The measured effect is strongest against pipelines that rely
  on captioners, taggers, CLIP-like encoders, or VLM synthetic labels.
- **Stealth–strength trade-off.** More imperceptible settings measurably reduce
  transfer.
- **Early evaluation.** Headline numbers are from 16 images; larger, more diverse
  evaluation is future work.

## 7. Ethics and intended use

VEIL-PGD is intended for defensive use: helping people make their own
images less reliable as training data when consent and opt-out mechanisms are absent,
opaque, or unenforced. It should not be used to degrade datasets you do not own, to
evade content-moderation or safety systems, or to mislead people about the visible
content of an image.

## 8. Future work

Planned directions to strengthen and better characterize the method:

- diversify held-out evaluation beyond CLIP-family encoders to measure true
  cross-architecture transfer;
- scale evaluation to 60 images with confidence intervals;
- add decoy-image feature targets for feature-only towers;
- evaluate additional value-ranked encoders (e.g. SigLIP2-giant, MetaCLIP-2-giant,
  Qwen3-VL vision, NVIDIA C-RADIO), each admitted only if a matched ablation shows it
  helps.

## 9. Reproducibility

The attack runs on a CUDA GPU.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements-lock.txt

# CSV manifest: "image_path,truth_label" per line
python -m ensemble.run_attack \
  --manifest examples/testset.csv --images examples/testset \
  --out runs/demo --steps 120 --eps 6 --subset 6 \
  --grad-norm --max-per-family 2 --min-feature 1 \
  --train full --metrics
```

Key flags: `--eps` (L∞ budget in `/255`), `--train {default,ablation,full}` (encoder
set; `full` is the complete ensemble used for the v0.1 results), `--lpips-weight` /
`--lpips-tau` / `--dct-keep` (perceptual budget), `--metrics` (PSNR/SSIM/ΔE/LPIPS).
Adversarial PNGs are written to `runs/<out>/adv/`, and `results.json` records
per-encoder margins and train/held-out flip rates.

### Repository layout

```text
ensemble/                          the v0.1 attack implementation
  attack.py                        EOT + ensemble + momentum-PGD loop
  encoders.py                      differentiable encoder interface; train/held-out sets
  loss.py                          per-encoder gradient aggregation and VMI support
  sampling.py                      family-aware subset sampling
  perceptual.py                    LPIPS, DCT low-pass, and stealth metrics
  eot.py                           JPEG-STE, blur, resize, and crop transforms
  run_attack.py                    attack runner and margin scoring
  towers/                          differentiable loaders for modern VLM vision towers
src/veil_pgd/                      legacy typographic-overlay CLI and service adapters
scripts/                           frontier evaluation, aggregation, test-set builders
research/                          design notes, scouting reports, and results
services/                          GPU inference service for legacy experiments
```

## 10. Citation

```bibtex
@software{veil_pgd_2026,
  author  = {cebeuq},
  title   = {VEIL-PGD: Vision-Encoder Imperceptible Layer for Training-Data Protection},
  year    = {2026},
  version = {0.1},
  url     = {https://huggingface.co/cebeuq/veil-pgd},
  note    = {EOT-hardened ensemble-PGD image-side protection against
             vision-language training-data ingestion.}
}
```

## 11. License

**PolyForm Noncommercial License 1.0.0** — see `LICENSE`. Free for noncommercial
personal, research, educational, nonprofit, and government use. Commercial use is not
granted under this license; contact the authors for a commercial arrangement.
