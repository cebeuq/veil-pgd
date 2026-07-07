# Training Data Protection — Consolidated Ensemble Plan

Date: 2026-07-06. This is the decision doc. It folds in three Composer 2.5 research
outputs — `v2_modern_towers.md`, `v2_transfer_techniques.md`, `v2_architecture.md` —
but the calls here are mine; where I overruled the agents it's marked **[OVERRULE]**.
Frontier (`gpt-5.5`, `gemini-3.5-flash`) stays strictly held-out (Mac-side eval only).

## Where v1 landed (baseline to beat)
- eps=16/255: 100% white-box, 74% held-out open encoders, gpt 55% / gemini 50% frontier — **but PSNR 26 dB (visible)**.
- Ablation: +AIMv2+DINOv2 lifted combined frontier 33%→42% at ~zero cost.
- Two levers proven: ensemble diversity (transfer) and eps (strength, but kills stealth).

## v2 goal
Push held-out + frontier transfer UP while making the perturbation **actually imperceptible**
(LPIPS ≤ ~0.08, PSNR ≥ ~34 dB), and report the full **stealth-vs-transfer Pareto curve**, not a single point.

---

## Decision 1 — Tower roster: newest-of-family, only what loads differentiably

Policy (per user): **default to the newest member of each family.** A tower earns a slot
only if (a) it's an architecturally distinct backbone (dedupe by encoder family) AND (b) it
empirically yields a differentiable gradient on the Sparks (verified by `ensemble/probe_towers.py`,
not by trusting docs).

**Verified facts (my checks, not agent claims):**
- All candidate HF repos resolve (HTTP 200); a fake control returned 401. 
- **Qwen3.5 vs Qwen3-VL vision configs are identical except `deepstack_visual_indexes` ([] vs [8,16,24])** — same ViT backbone; DeepStack is an LLM-injection detail irrelevant to our patch-token attack. → **Use Qwen3.5** (newer weights), fall back to Qwen3-VL only if `transformers 5.13` lacks the `qwen3_5` vision class.

**Planned v2 additions — EMPIRICALLY PROBED on spark2 (`ensemble/probe_towers.py`):**
| Family | Newest pick | Repo | Distinct? | **Probe result** |
|--------|-------------|------|-----------|------------------|
| Qwen native-res ViT | **Qwen3.5** | `Qwen/Qwen3.5-9B` | yes (dynamic-res, VLM-tuned) | ✅ **LOADS, grads flow** (feat 1×1152, 19 GB; nan was fp16/synthetic-input artifact — fix dtype at integration) |
| Pixtral NaViT | **Ministral-3** | `mistralai/Ministral-3-8B-Instruct-2512` | yes (2D-RoPE var-res) | ✅ **LOADS, grads flow** (feat 1×1024, 11.8 GB) |
| AIMv2 | aimv2-huge | timm | yes (autoregressive) | ✅ works (v1) |
| DINOv2 | dinov2-L-reg | timm | yes (self-supervised) | ✅ works (v1) |
| MoonViT (Kimi) | `moonshotai/MoonViT-SO-400M` | — | yes (native-res) | ⚠️ **FAIL**: custom modeling incompatible w/ transformers 5.13 (`all_tied_weights_keys`). Worth-the-effort: pin/patch transformers |
| InternViT | `OpenGVLab/InternViT-300M-448px-V2_5` | — | yes (tiling ViT) | ⚠️ **FAIL**: needs `flash_attn` (not on aarch64). Worth-the-effort: build flash_attn or find SDPA path |

So the two **newest, distinct, loadable** towers to add now are **Qwen3.5 + Pixtral/Ministral-3** — both exactly the "modern LLM vision tower" the user asked for. MoonViT + InternViT are high-value but need loader surgery (deferred to a worth-the-effort tier, not phase 1).

**[OVERRULE] Dropped from agent A's list:**
- **MiniMax-M3** (428B, 59 shards) and **Kimi K2.7 full** (595 GB) — absurd download for a ~0.5B tower; use the standalone MoonViT for Kimi's encoder, and defer MiniMax-M3 unless a standalone vision repo appears.
- **GLM-4.6V** — dedupes to AIMv2 we already have. No diversity.
- **Gemma 4 (31B)** — big download; the vision tower is genuinely distinct (soft-token budget) so it's "worth-the-effort tier," but not phase 1.
- **Llama-4** — gated + EU license friction. Skip.
- **Qwen2.5-VL** — agent A noted it's *more* distinct than Qwen3.5 (custom window ViT vs SigLIP2-init). Keep as a candidate ONLY if probe shows Qwen3.5 adds little; otherwise the user's "newest" preference wins.

Held-out towers (never trained on, measure open-transfer): keep v1's DFN/EVA-E/SigLIP2-SO400m + mark one new-family tower held-out.

---

## Decision 2 — Attack upgrades (adopt cheap high-ROI, defer the rest)

From `v2_transfer_techniques.md`, ranked by evidence-to-cost. **[OVERRULE]** I'm NOT
implementing the full 16-technique stack — most are sublinear add-ons. Phase order:

**P0 (do first, cheap, high ROI):**
1. **Per-encoder gradient L2-normalization** before aggregation (arch doc §1.2) — stops bigG/InternViT dominating; this is the fix that makes feature towers actually pull their weight.
2. **Stratified subset sampling** — guarantee ≥1 feature tower + cap same-family per step.
3. **Perceptual budget:** drop eps to 8/255 + **LPIPS penalty** (τ≈0.08) + **DCT low-pass** mask. This is the imperceptibility win and DCT *also* helps JPEG survival.
4. **VMI (variance-tuned momentum)** — drop-in replacement for plain MI-FGSM sign step; well-established transfer gain.

**P1 (after P0 shows a clean Pareto point):**
5. **CWA** (common-weakness / sharpness-aware ensemble aggregation) — the single best-evidenced ensemble-transfer method (demonstrated on Bard).
6. **DI + TI** input diversity inside EOT.
7. **Decoy-image feature target** for feature towers (pull toward a reference decoy image's features, not just repel) — gives text-less towers a *direction*.

**[OVERRULE] Defer / probably skip:** SVRE (marginal over subset+VMI), CoA-lite, SEA-FTS, Ghost, SGMA, cross-prompt bank (our eval uses one caption prompt; revisit only if frontier prompt-sensitivity shows up). AttackVLM query-based = different threat model, out of scope.

---

## Decision 3 — Perceptual & EOT
- LPIPS (alex) on-GPU, `linf_plus_penalty` mode default; also report PSNR/SSIM/ΔE2000-p95 per image.
- EOT: keep v1 set + JPEG **QF curriculum** and `eot_samples=2`. **[OVERRULE]** skip DiffJPEG-STE for now — BPDA already gave +0.195 JPEG survival; not worth 2 days until the curve says JPEG is the bottleneck.

## Decision 4 — Eval / sweep (focused, not 120 cells)
- Image set: **60** (v1's 40 Imagenette + 20 more same classes). **[OVERRULE]** skip COCO for now (keep v1 comparability; add later if needed).
- **Pruned sweep matrix** (~12 cells, not 40):
  - eps ∈ {6, 8, 12} × perceptual ∈ {off, LPIPS τ0.08} × tower_set ∈ {v1_10, v2_new}
  - fixed: steps 200, subset 6, eot_samples 2.
- Metric: post-JPEG flip rate (held-out open encoders + frontier) vs LPIPS → Pareto curve.

## Decision 5 — Dual-Spark orchestration
- **spark1:** eps × perceptual sweep on the v2 tower set.
- **spark2:** tower-set ablation (v1_10 vs v2_new) + subset_k.
- 128 GB fits all towers resident; **sequential per-encoder backward** to bound activation memory. setsid launches, rsync results to Mac, frontier eval on Mac.

## Build order (realistic, pruned from arch doc's 8-14 d)
| Phase | Deliverable | Effort |
|-------|-------------|--------|
| P0 | grad-norm + stratified sampling + LPIPS/DCT perceptual + VMI in `attack.py`/new `loss.py`,`sampling.py`,`perceptual.py`; reproduce v1 | 2 d |
| P1 | wire verified new towers (probe results) into registry w/ `family`; sequential backward | 1-2 d |
| P2 | 60-img set + pruned sweep + `aggregate_curve.py`; run on both Sparks | 1-2 d |
| P3 | CWA + DI/TI + decoy-image target; re-run best cell | 1-2 d |
| P4 | package `python -m ensemble.attack` + YAML config | 0.5 d |

**Success gate:** a Pareto point at **LPIPS ≤ 0.08 with ≥ v1's frontier flip** — i.e., same/better transfer at genuinely-imperceptible instead of visible. If we can't beat v1's transfer at lower LPIPS, the honest finding is "imperceptible + frontier is near the ceiling," and we position as an open-captioner tool.

## Open risks (honest)
- Newest towers may not load in transformers 5.13 (new model_types) → probe decides; fallback = same-encoder sibling.
- Dynamic-res towers (Qwen/MoonViT/Pixtral) need grid-metadata plumbing to keep gradients flowing — real integration effort, per-tower.
- Frontier transfer has a ceiling no ensemble removes (proprietary towers). v2 may improve *stealth at equal transfer* more than raw transfer %.
