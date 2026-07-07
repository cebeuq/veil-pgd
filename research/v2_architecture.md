# Ensemble EOT-PGD v2 — Architecture & Implementation Plan

Date: **2026-07-06**. Status: design spec (pre-implementation).  
Builds on v1 (`ensemble/*.py`, `runs/v1_*`, `research/ensemble_v1_findings.md`).  
Plugs in concurrent research: `research/v2_modern_towers.md` (tower roster) and `research/v2_transfer_techniques.md` (transfer + perceptual-bound SOTA).

---

## 0. v2 goals (measurable)

| Axis | v1 baseline | v2 target |
|------|-------------|-----------|
| **Transfer** | ~55% frontier flip @ eps16, PSNR 26 dB | ≥40% frontier flip at **LPIPS ≤ 0.08** (≈ PSNR 32+ dB visually) |
| **Held-out open** | 74% margin flip @ eps16 | ≥50% @ perceptual operating point |
| **Stealth** | eps-only; 26–28 dB PSNR | **Pareto curve**: report flip rate vs LPIPS / ΔE2000 / PSNR |
| **Scale** | 40 Imagenette imgs, 10 towers | **60–100 imgs**, **12–16 towers**, dual-Spark sweeps |
| **Packaging** | `run_attack.py` CLI flags | **YAML + `python -m ensemble.attack`** single-image entrypoint |

**Frontier rule (unchanged):** `gpt-5.5` and `gemini-3.5-flash` are **never** loaded on Spark; evaluated only via `scripts/eval_frontier_adv.py` on Mac.

---

## 1. LOSS — mixed contrastive + feature, per-encoder grad norm

### 1.1 Loss terms (per encoder `e`, image `x`, clean `x₀`)

**Contrastive encoders** (`kind="contrastive"` — open_clip, SigLIP2-NaFlex if wired with text tower):

```
L_con(e) = cos(f_e(x), t_decoy) − cos(f_e(x), t_truth)     # targeted decoy margin (v1)
```

**Feature encoders** (`kind="feature"` — timm, HF vision towers from `v2_modern_towers.md`):

Two modes (configurable per tower or globally):

```
L_repel(e)  = −cos(f_e(x), f_e(x₀))                        # v1 untargeted repel
L_feat_tgt(e) = −cos(f_e(x), f_e(x_decoy_img))             # NEW: pull toward decoy *image* features
```

`x_decoy_img` = a fixed reference image for the decoy class (see §5.3). Precompute `f_e(x_decoy_img)` once per encoder at attack start (detached). Use when a tower has no text head but we still want targeted semantics (AIMv2, DINOv2, Qwen ViT, etc.).

**Combined per-encoder loss:**

```
L_e = 𝟙_con · w_c · L_con + 𝟙_feat · (w_r · L_repel + w_ft · L_feat_tgt)
```

Default weights (tunable in YAML): `w_c=1.0`, `w_r=0.4`, `w_ft=0.6`. Rationale: feature towers helped transfer in v1 ablation (+9 pp frontier) via repel; adding `L_feat_tgt` gives them a decoy direction without inventing a fake text tower.

### 1.2 Per-encoder gradient normalization (critical v2 change)

v1 normalizes only the **final** aggregated gradient (`grad.abs().mean()`). Large towers (bigG, InternViT) can dominate the sum before that step.

**v2:** compute loss and gradient **per encoder**, normalize each, then aggregate:

```python
for enc in chosen:
    loss_e = encoder_loss(enc, ...)
    grad_e = autograd.grad(loss_e, delta, retain_graph=True)[0]
    grad_e = grad_e / (grad_e.norm(p=2) + 1e-8)   # L2 norm per encoder
    grad_sum += grad_e
grad = grad_sum / len(chosen)
```

Optional **family rebalancing** (§2): multiply `grad_e` by `1 / sqrt(count_in_family)` before summing so three SigLIP-family CLIPs don't outweigh one Pixtral tower.

**Contrastive vs feature global scale:** after per-encoder norm, apply kind weights:

```
grad_agg = (Σ grad_e_con * w_c) + (Σ grad_e_feat * w_feat_global)
```

Default `w_feat_global = 1.0`; sweep `{0.75, 1.0, 1.25}` if feature towers under-contribute.

### 1.3 Perceptual penalty (see §3) in the loss

When using **penalty mode** (not projection-only):

```
L_total = L_attack + λ_lpips · max(0, LPIPS(x₀+δ, x₀) − τ_lpips)²
```

Attack loss `L_attack` is the EOT-averaged ensemble mean above.

### 1.4 Plug-in: `v2_transfer_techniques.md`

Reserve hooks in `ensemble/loss.py`:

| Technique | Integration point |
|-----------|-------------------|
| DI / TI-FGSM | `attack.py`: momentum input = `x₀ + δ` or pooled clean grads |
| Spectrum damping | `attack.py`: FFT mask on `grad` before sign |
| Grad diversity | `sampling.py`: anti-correlated subset selection |
| Input diversity | `eot.py`: micro-translate/scale before forward |
| Cosine margin variant | `loss.py`: `L_con = margin − cos(f,t_decoy) + cos(f,t_truth)` |

Implement as optional `AttackCfg` flags; default off for phase 1.

### 1.5 File changes

| File | Action |
|------|--------|
| **`ensemble/loss.py`** (new) | `encoder_loss()`, `aggregate_grads()`, decoy-image feature cache |
| **`ensemble/attack.py`** | Thin loop: call `loss.py`, perceptual step, MI-FGSM update |
| **`ensemble/attack.py` `AttackCfg`** | Add `w_feat_tgt`, `w_feat_global`, `grad_norm: "l2"|"linf_mean"`, transfer flags |

---

## 2. SAMPLING — stratified stochastic subset

### 2.1 Encoder families (for balance)

Define in `ensemble/encoders.py` (extend as `v2_modern_towers.md` lands):

```python
ENCODER_FAMILIES = {
    "clip_openai_laion": [...],
    "eva_dfn_metaclip": [...],
    "siglip": [...],           # max 1 in subset unless ablation
    "convnext_cnn": [...],
    "qwen_vit": [...],
    "internvit": [...],
    "pixtral_navit": [...],
    "meta_vision": [...],      # mllama, llama4 metaclip
    "aimv2_glm": [...],
    "dinov2_ssl": [...],
    "timm_misc": [...],
}
```

Each `Encoder` gets `family: str` field at load time.

### 2.2 Stratified subset algorithm (`ensemble/sampling.py`)

Per PGD step, given pool `E`, target size `k`, RNG:

1. Partition `E` by `family`.
2. **Hard constraint:** `≥1` encoder with `kind=="feature"` if any feature towers in pool (else fall back to contrastive-only).
3. **Round-robin across families:** shuffle family order; pop one random encoder per family until `k` reached or families exhausted.
4. **Fill remainder:** uniform random from encoders not yet chosen, **excluding** same-family duplicates when an alternative family exists (cap: max 2 per family per step unless `k > num_families`).
5. **SigLIP cap:** at most **1** SigLIP-family encoder per step (prevents 5 SigLIPs in a 8-clip pool).

Pseudocode signature:

```python
def sample_subset(encoders: list[Encoder], k: int, rng: random.Random,
                  min_feature: int = 1, max_per_family: int = 2) -> list[Encoder]
```

### 2.3 Interaction with momentum

- Subset changes every step → gradient direction is non-stationary. **Keep MI-FGSM** (`momentum=0.9`); literature shows momentum smooths subset noise.
- **Do not reset** `grad_mom` on subset change (v1 behavior is correct).
- Optional (phase 3, from transfer doc): **slow subset** — resample every `R` steps (e.g. `R=10`) to reduce variance; default `R=1`.

### 2.4 Subset size schedule

Default `k = min(6, |E|)` for full tower set; sweep `k ∈ {4, 6, 8}` on Spark2. Larger `k` improves transfer, costs linearly in backward passes.

---

## 3. PERCEPTUAL BUDGET — LPIPS + optional ΔE2000

### 3.1 Problem

Raw L∞ at eps 12–16/255 yields PSNR 26–28 dB — visible texture. v2 treats **perceptual distance** as a first-class budget alongside L∞.

### 3.2 On-GPU LPIPS (primary)

New module **`ensemble/perceptual.py`**:

- Load `lpips.LPIPS(net='alex')` once on Spark (already in env from vision service work).
- **Differentiable path:** operate on `[0,1]` tensors; LPIPS expects `[-1,1]` → `x_lp = x * 2 - 1`.
- **Resize:** LPIPS Alex expects 64×64+; downsample both `x₀` and `x_adv` to **256×256** bilinear inside the module (consistent, cheap).
- VRAM: ~0.2 GB fp32 weights; keep **frozen**, eval mode.
- Compute **once per PGD step** on `x_adv = x₀ + δ` (not inside every EOT draw — too expensive; EOT already simulates robustness).

### 3.3 ΔE2000 (secondary, eval + optional penalty)

- **Not native in torch** on aarch64 without `colormath`/`python-colormath` CPU loops.
- **v2 approach:**
  - **Eval/reporting:** compute ΔE2000 p95 on CPU in `run_attack.py` post-attack via `skimage.color.deltaE_ciede2000` (RGB→Lab), stored in `results.json`.
  - **In-loop penalty (optional, phase 2):** lightweight GPU surrogate — `F.l1_loss(rgb2lab_approx(x_adv), rgb2lab_approx(x₀))` with fixed linear RGB→Lab matrix (differentiable, not true CIEDE2000 but correlated). Use only if LPIPS alone doesn't tighten stealth enough.

### 3.4 Budget modes (config `perceptual.mode`)

| Mode | Mechanism | When to use |
|------|-----------|-------------|
| **`linf_only`** | v1 behavior | Baseline reproduction |
| **`linf_plus_penalty`** | `L_total += λ·relu(LPIPS−τ)²`; clip L∞ | Default v2 — smooth tradeoff |
| **`linf_plus_project`** | After FGSM step, if LPIPS > τ, scale `δ` toward 0 via binary search (5 iters) | Hard stealth cap |
| **`perceptual_primary`** | τ_lpips main budget; L∞ cap = safety ceiling (e.g. 8/255) | Stealth-first operating points |

**Recommended default:** `linf_plus_penalty` with `τ_lpips=0.08`, `λ=2.0`, `eps=8/255` safety cap.

**Projection detail (`linf_plus_project`):**

```python
if lpips(x0, x0+delta) > tau:
    lo, hi = 0.0, 1.0
    for _ in range(5):
        mid = (lo+hi)/2
        if lpips(x0, x0 + mid*delta) <= tau: lo = mid
        else: hi = mid
    delta = lo * delta
```

Always finish with L∞ clip and `[0,1]` box.

### 3.5 Reporting metrics (every attack)

Store in `results.json` per image:

- `psnr`, `ssim` (skimage, CPU, fast)
- `lpips` (torch, same 256 resize as attack)
- `deltaE2000_p95` (CPU, full res or 512 max side)

---

## 4. EOT — expanded transform set

### 4.1 v1 recap

`ensemble/eot.py`: independent Bernoulli draws — JPEG-STE (85%), resize (60%), blur (40%), crop (35%).

### 4.2 v2 transform catalog

Add to **`ensemble/eot.py`** with registry pattern:

| Transform | Params | Prob (strong) | Notes |
|-----------|--------|---------------|-------|
| `jpeg_ste` | Q∈[50,95] | 0.85 | keep |
| `resize_roundtrip` | scale∈[0.5,1.0] | 0.60 | keep |
| `gaussian_blur` | σ∈[0.3,1.5] | 0.35 | keep |
| `random_crop_pad` | keep∈[0.82,0.98] | 0.30 | keep |
| **`jpeg_double`** | Q1,Q2∈[60,90] | 0.25 | social-media re-save |
| **`awgn`** | σ∈[0.002,0.02] | 0.20 | camera noise; differentiable |
| **`brightness_jitter`** | ±∈[0.95,1.05] | 0.25 | scraper auto-exposure |
| **`perspective_weak`** | skew≤2% | 0.15 | `kornia` or grid_sample; STE on borders |
| **`center_crop_resize`** | crop∈[0.85,1.0] | 0.25 | thumbnail pipeline |
| **`quantize_8bit`** | STE | 0.15 | web palette |

### 4.3 Ordering (always applied in this pipeline)

1. **Geometric:** crop → perspective → resize roundtrip  
2. **Photometric:** brightness → AWGN → blur  
3. **Compression:** JPEG (possibly double) → quantize  

Rationale: matches scraper order (crop/resize then recompress); JPEG last so STE gradients reflect final distribution.

### 4.4 Draws per step vs cost

| Config | `eot_samples` | Relative step cost | Use |
|--------|---------------|-------------------|-----|
| fast | 1 | 1× | smoke / sweep coarse |
| default | 2 | ~2× | production attacks |
| strong | 4 | ~4× | final eval of best operating point |

Average transforms per draw: ~2.5 ops. At `eot_samples=2`, ~5 forward views per encoder per step.

**Cost rule:** `eot_samples × |chosen| × steps` dominates. For 200 steps, 6 encoders, 2 EOT ≈ 2400 encoder forwards — budget ~3–5 min/img on Spark with sequential tower backward (see §6).

### 4.5 Plug-in: `v2_transfer_techniques.md`

- **Input diversity (IDI):** apply micro `scale∈[0.9,1.1]` + `pad_crop` *before* ensemble forward, inside each EOT sample.
- **Checklist eval transform:** separate `apply_eval_eot` (fixed JPEG Q85 only) for scoring — don't mix with training EOT.

---

## 5. SWEEP + EVAL HARNESS

### 5.1 Image set (60–100 images)

**Source:** extend `scripts/build_testset.py`:

| Component | Count | Source |
|-----------|-------|--------|
| Imagenette val | 40 | existing `frgfm/imagenette` 320px (keep v1 comparability) |
| Imagenette train | +20 | same 10 classes, non-overlapping indices |
| COCO val2017 (optional) | +20 | `datasets.load_dataset("coco", split="validation")` — single prominent object, filter by area |

Target manifest: **`examples/testset_v2.csv`** (80 imgs default). Tier tags (`iconic` / `ordinary` / `ambiguous`) preserved in CSV column 3 for stratified reporting.

Decoy map: extend `DECOYS` in config YAML (not hardcoded in `run_attack.py`).

### 5.2 Sweep matrix

**Primary axes** ( Cartesian product, pruned by dual-Spark assignment §6):

| Parameter | Values | Notes |
|-----------|--------|-------|
| `eps` (L∞) | `{4, 6, 8, 12, 16}` /255 | stealth curve |
| `tau_lpips` | `{0.06, 0.08, 0.10, 0.12}` | perceptual cap/penalty |
| `perceptual.mode` | `{linf_only, linf_plus_penalty}` | phase 1 |
| `subset_k` | `{4, 6, 8}` | Spark2 only |
| `tower_set` | `v1_10`, `v2_12`, `v2_16` | from `v2_modern_towers.md` |
| `w_feat_tgt` | `{0, 0.6}` | ablation |
| `steps` | `200` (fixed) | reduce to 100 for coarse sweep |

**Pruned full factorial:** ~120 cells → run **~40 cells** after grid pruning (fix `steps=200`, drop `w_feat_tgt=0` except one ablation row).

Naming: `runs/v2/{spark}/{cell_id}/` where `cell_id = eps8_lp08_k6_v2_12`.

### 5.3 Success metrics & Pareto curve

**Primary success (per image, per model):**

```
flip = (semantic_dist(adv_label, truth) ≥ 0.5) AND (semantic_dist(clean_label, truth) < 0.5)
```

Same `FLIP_TAU=0.5` as `eval_frontier_adv.py`. Post-JPEG Q85 always.

**Secondary (open encoders, Spark-side):**

```
margin_flip = (margin(adv_jpeg) > 0) AND (margin(clean) < 0)
```

**Aggregate reports** (`scripts/aggregate_curve.py`):

| Metric | Definition |
|--------|------------|
| `frontier_flip_rate` | mean over gpt-5.5 + gemini-3.5-flash |
| `heldout_open_flip_rate` | DEFAULT_HELDOUT contrastive encoders |
| `train_flip_rate` | in-ensemble (sanity) |
| `mean_lpips` | stealth |
| `pareto` | sort cells by `mean_lpips` ascending, plot `frontier_flip_rate` |

**Strict held-out:** frontier models never appear in `train` encoder list; `v2_modern_towers.md` towers are train-only; DEFAULT_HELDOUT unchanged + any tower explicitly marked `heldout: true` in encoder registry.

### 5.4 File changes

| File | Action |
|------|--------|
| **`ensemble/config.py`** (new) | Pydantic/dataclass schema for YAML |
| **`configs/v2_sweep.yaml`** (new) | sweep grid + tower sets |
| **`configs/decoys.yaml`** (new) | truth→decoy map |
| **`ensemble/run_attack.py`** | Load YAML, write richer `results.json`, perceptual metrics |
| **`scripts/build_testset.py`** | `--n 80`, optional COCO add |
| **`scripts/aggregate_curve.py`** (new) | merge `results.json` + `frontier_eval.json` → `curve.csv` / `curve.md` |
| **`scripts/eval_frontier_adv.py`** | Add `--all`, batch over runs; write `frontier_eval.json` with `cell_id` |
| **`scripts/sweep_launcher.sh`** (new) | dual-Spark orchestration (§6) |

---

## 6. DUAL-SPARK ORCHESTRATION

Hardware: **spark1**, **spark2** — GB10, 128 GB unified, aarch64, torch 2.12+cu130.

### 6.1 Work split strategy

| Spark | Responsibility | Rationale |
|-------|----------------|-----------|
| **spark1** | **eps × perceptual** sweep at fixed `tower_set=v2_12`, `subset_k=6` | Needs full tower resident set |
| **spark2** | **subset_k × tower_set** ablation at fixed `eps=8`, `tau_lpips=0.08` | Measures diversity vs cost |
| **Both** | Image sharding when a single cell has >40 imgs | `run_attack.py --shard i/N` |

Shard formula: `rows[i::N]` for shard `i` of `N`.

### 6.2 VRAM budget table (fp16, batch=1, 512×512 working image)

Estimates for **simultaneous resident** towers (forward+backward through vision). Use **sequential tower mode** when sum exceeds ~90 GB.

| Tower | Weight (GB) | Act+grad (GB) | Family |
|-------|-------------|---------------|--------|
| OpenCLIP ViT-L/14 | 0.6 | 3–4 | clip |
| OpenCLIP ViT-H/14 | 1.3 | 4–8 | clip |
| OpenCLIP ViT-bigG-14 | 3.6 | 10–18 | clip |
| EVA02-L/336 | 0.8 | 4–6 | eva |
| SigLIP2 SO400M (open_clip) | 0.8 | 3–6 | siglip |
| ConvNeXt-XXL | 1.2 | 5–8 | cnn |
| DFN-H14-378 | 1.3 | 4–8 | eva_dfn |
| MetaCLIP-L14 | 0.6 | 3–4 | eva_dfn |
| **timm AIMv2-huge** | 1.2 | 5–8 | aimv2 |
| **timm DINOv2-L** | 0.6 | 3–5 | dinov2 |
| **Qwen2.5-VL ViT** (tower only) | 0.8 | 4–8 | qwen |
| **InternViT-300M** | 0.6 | 3–6 | intern |
| **Pixtral ViT** | 0.8 | 4–8 | pixtral |
| **Mllama vision** | 2.4 | 8–12 | meta |
| **SigLIP2 NaFlex** (HF) | 0.8 | 4–7 | siglip |
| LPIPS Alex | 0.2 | 0.5 | — |
| **Perturbation δ + activations** | — | ~2–4 | — |

**Resident set policies:**

| Profile | Towers loaded | Est. peak (sequential bwd) | Est. peak (parallel bwd) |
|---------|---------------|----------------------------|--------------------------|
| `v1_10` | 8 CLIP + 2 timm | ~25–35 GB | ~70 GB (tight) |
| `v2_12` | v1_10 + Qwen + Intern300M | ~35–45 GB | ~85 GB → **use sequential** |
| `v2_16` | v2_12 + Pixtral + Mllama + NaFlex | ~50–60 GB | **>100 GB → must rotate** |

### 6.3 Tower residency vs rotating

**spark1 `v2_12` (recommended):**

- **Resident:** all 12 towers in GPU memory for duration of sweep (fits ~45 GB weights + headroom).
- **Backward mode:** `sequential` — one encoder backward at a time, accumulate normalized grads (§1.2). Avoids parallel autograd OOM.

**spark2 `v2_16` rotation:**

- **Resident core (8):** diverse CLIP anchors + Qwen + Intern + Pixtral (always in subset pool).
- **Rotating pool (4):** Mllama, NaFlex, bigG, AIMv2-1B — load on demand per attack image if `--rotate heavy`.
- Implementation: `ensemble/encoder_pool.py` with `load_subset(names)` / `evict()`.

### 6.4 Launch commands (persistent)

```bash
# spark1 — eps × lpips sweep, shard 0/2
setsid bash -c 'cd ~/projects/veil-pgd && \
  python -m ensemble.run_attack \
    --config configs/v2_sweep.yaml --cell eps_sweep --shard 0/2 \
    --manifest examples/testset_v2.csv --images examples/testset \
    > logs/v2_spark1_eps_shard0.log 2>&1' < /dev/null &

# spark2 — tower/subset ablation, shard 1/2
setsid bash -c 'cd ~/projects/veil-pgd && \
  python -m ensemble.run_attack \
    --config configs/v2_sweep.yaml --cell tower_ablation --shard 1/2 \
    --manifest examples/testset_v2.csv --images examples/testset \
    > logs/v2_spark2_tower_shard1.log 2>&1' < /dev/null &
```

**Collection:** `rsync -av spark1:~/projects/veil-pgd/runs/v2/ runs/v2/` (or NAS per klaus-nas skill). Mac runs `eval_frontier_adv.py --run-glob 'runs/v2/*/'` then `aggregate_curve.py`.

### 6.5 Timing budget (per image, v2_12, 200 steps, k=6, eot=2, sequential)

~4–6 min/image → 80 imgs × 20 cells ≈ 27–53 GPU-hours per Spark (plan 2–3 days wall with 2 Sparks).

---

## 7. PACKAGING — reusable `attack` entrypoint

### 7.1 CLI surface

```bash
# Single image (primary UX)
python -m ensemble.attack \
  --image path/to.jpg --truth "golf ball" --decoy volcano \
  --config configs/attack_default.yaml \
  --out adv.png

# Batch (current runner, config-driven)
python -m ensemble.run_attack --config configs/v2_sweep.yaml --cell eps8_lp08
```

### 7.2 YAML schema (`configs/attack_default.yaml`)

```yaml
attack:
  eps: 0.03137          # 8/255
  steps: 200
  step_size: 0.00588    # 1.5/255
  subset: 6
  eot_samples: 2
  momentum: 0.9
  seed: 0

loss:
  w_target: 1.0
  w_repel: 0.4
  w_feat_tgt: 0.6
  w_feat_global: 1.0
  grad_norm: l2

perceptual:
  mode: linf_plus_penalty
  tau_lpips: 0.08
  lambda_lpips: 2.0

encoders:
  train: v2_12          # registry key -> list in encoders.py
  heldout: default_heldout
  backward: sequential  # sequential | parallel

eot:
  preset: strong_v2     # transform probabilities

decoys:
  default: jellyfish
  map_file: configs/decoys.yaml
```

### 7.3 New / modified files

| File | Purpose |
|------|---------|
| **`ensemble/__main__.py`** | `python -m ensemble.attack` dispatch |
| **`ensemble/attack_cli.py`** (new) | Single-image CLI |
| **`ensemble/config.py`** | Load/validate YAML → `AttackCfg` + `EncoderCfg` |
| **`ensemble/encoder_pool.py`** (new) | Resident/rotate lifecycle, sequential backward driver |
| **`ensemble/encoders.py`** | Registry keys `v2_12`, `v2_16`; `family` field; HF loaders from `v2_modern_towers.md` |
| **`configs/*.yaml`** | Operating points |

---

## 8. Encoder registry plug-in (`v2_modern_towers.md`)

`ensemble/encoders.py` extensions (no attack-loop changes when adding towers):

```python
TOWER_SETS = {
    "v1_10": ABLATION_TRAIN,
    "v2_12": DEFAULT_TRAIN + ["aimv2-huge-336", "dinov2-L-reg",
              "qwen25-vl-vit", "internvit-300m-448"],
    "v2_16": "v2_12" + ["pixtral-vit", "mllama-vision", "siglip2-naflex"],
}

def load_encoder(name: str) -> Encoder: ...
def load_tower_set(key: str, resident_only: bool = False) -> list[Encoder]: ...
```

HF vision towers implement same `Encoder` interface:

- `image_feat(x)` via tower-specific preprocess (processor metadata stored on `Encoder`)
- `kind="feature"`, `backend="hf"`
- `family` assigned per §2.1

**Held-out policy:** towers in `DEFAULT_HELDOUT` + **one** representative from each new family marked held-out in YAML (e.g. `internvit-300m-heldout` copy) — never the exact checkpoint used in training.

---

## 9. Phased build order & effort

| Phase | Deliverables | Effort | Depends on |
|-------|--------------|--------|------------|
| **P0 — Refactor skeleton** | `loss.py`, `sampling.py`, `config.py`, YAML load; reproduce v1 numbers on `v1_10` | **1–2 d** | — |
| **P1 — Perceptual budget** | `perceptual.py`, penalty+project modes, metrics in `results.json` | **1–2 d** | P0 |
| **P2 — EOT v2** | Expanded `eot.py`, presets, `eot_samples=2` default | **0.5–1 d** | P0 |
| **P3 — Towers** | `encoders.py` registry + 2–4 HF towers from `v2_modern_towers.md`; `encoder_pool.py` sequential mode | **2–3 d** | modern towers doc |
| **P4 — Sweep harness** | `testset_v2` (80 imgs), `v2_sweep.yaml`, `aggregate_curve.py`, sharding | **1–2 d** | P1, P3 |
| **P5 — Dual-Spark** | `sweep_launcher.sh`, residency profiles, rsync collect | **0.5–1 d** | P4 |
| **P6 — Packaging** | `python -m ensemble.attack`, `attack_default.yaml`, docs | **0.5–1 d** | P0 |
| **P7 — Transfer plug-ins** | Flags from `v2_transfer_techniques.md` (DI, spectrum, etc.) | **1–2 d** | transfer doc, P4 baseline |

**Total:** ~8–14 engineer-days (parallelizable: P6 with P1; P7 after first Pareto point).

**Validation gates:**

1. P0: `v2_10` @ eps12 matches `runs/v1_eps12` held-out flip within ±5%.
2. P1: LPIPS penalty reduces mean LPIPS by ≥30% at ≤10 pp flip cost.
3. P4: Full curve CSV with ≥30 cells and 80 imgs.

---

## 10. File-by-file summary

| Path | v2 change |
|------|-----------|
| `ensemble/encoders.py` | `family`, `TOWER_SETS`, HF loaders, held-out tags |
| `ensemble/attack.py` | Slim PGD loop; delegates loss/sampling/perceptual |
| `ensemble/loss.py` | **NEW** — per-encoder losses + grad norm aggregate |
| `ensemble/sampling.py` | **NEW** — stratified subset |
| `ensemble/perceptual.py` | **NEW** — LPIPS (+ optional Lab surrogate) |
| `ensemble/eot.py` | Transform registry, ordering, presets |
| `ensemble/config.py` | **NEW** — YAML → dataclasses |
| `ensemble/encoder_pool.py` | **NEW** — VRAM-aware load/sequential backward |
| `ensemble/attack_cli.py` | **NEW** — single-image entry |
| `ensemble/__main__.py` | **NEW** — module dispatch |
| `ensemble/run_attack.py` | Config-driven batch, sharding, rich metrics |
| `configs/attack_default.yaml` | **NEW** |
| `configs/v2_sweep.yaml` | **NEW** |
| `configs/decoys.yaml` | **NEW** |
| `scripts/build_testset.py` | 80–100 image support |
| `scripts/aggregate_curve.py` | **NEW** — Pareto assembly |
| `scripts/sweep_launcher.sh` | **NEW** — dual-Spark setsid |
| `scripts/eval_frontier_adv.py` | Batch mode, run metadata |
| `research/v2_modern_towers.md` | **INPUT** — tower list → registry |
| `research/v2_transfer_techniques.md` | **INPUT** — optional attack flags |

---

## 11. Default operating point (recommended starting YAML)

```yaml
# configs/attack_default.yaml — "stealth-balanced"
attack: {eps: 0.03137, steps: 200, step_size: 0.00588, subset: 6, eot_samples: 2, momentum: 0.9}
loss: {w_target: 1.0, w_repel: 0.4, w_feat_tgt: 0.6, grad_norm: l2}
perceptual: {mode: linf_plus_penalty, tau_lpips: 0.08, lambda_lpips: 2.0}
encoders: {train: v2_12, backward: sequential}
eot: {preset: strong_v2}
```

Expected outcome (hypothesis): **~35–45% frontier flip** post-JPEG at **LPIPS ~0.07–0.09**, vs v1's 55% @ 0.15+ LPIPS equivalent.

---

*End of v2 architecture spec.*
