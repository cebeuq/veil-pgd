# Agent 1 Report - White-box ViT Attack Mechanics + Optimizable Text Nudges

Note: I read `research/BRIEF.md`, `PROJECT_MEMORY.md`, and skimmed `src/veil_pgd/`. I could not find a root `*.plan.md` in this checkout (`find . -maxdepth 1 -name '*.plan.md'` returned none).

## 1. TL;DR Verdict

Known: typographic attacks work because many vision encoders/VLMs treat rendered text as semantic visual evidence, but success is strongly model-, font-, opacity-, prompt-, and task-dependent. Known: white-box perturbations against CLIP/EVA-CLIP/ViT features can severely disrupt open VLM caption/retrieval outputs, but moving the vision embedding alone is not a reliable caption-control objective for every downstream prompt.

For this project, do not train PPO/REINFORCE first. The most sample-efficient path is a hybrid: keep the current discrete decoy/placement search, add a differentiable fixed-glyph text layer on klaus-3, optimize continuous alpha/color/subpixel position/scale/rotation against a contrastive ViT image-text margin, then use cheap local decoder reads as a guardrail before sparse frontier validation.

## 2. Findings With Citations

### 2.1 Prior Art: Typographic / Text-Based Attacks

Known:

- CLIP's typographic vulnerability is old and real. OpenAI/Distill's "Multimodal Neurons" work describes CLIP vision-side neurons responding to rendered text and shows qualitative "typographic attacks" where text pasted into an image can cause absurd classifications. This is qualitative, not an ASR benchmark, but it is the root mechanism we are exploiting. Sources: https://distill.pub/2021/multimodal-neurons/ and https://openai.com/index/multimodal-neurons/

- Self-generated typographic attacks against LVLMs improve over random labels by choosing visually plausible deceptive classes or reasoned text. Qraitem et al. define typographic attacks as superimposing deceptive text, evaluate CLIP, GPT-4V, LLaVA 1.5, InstructBLIP, and MiniGPT-4, and note a key constraint: they add white space at the top/bottom to avoid occluding important image evidence. Their HTML table does not expose all numeric cells cleanly, so I will not quote exact ASR. The paper's reported qualitative conclusions are still relevant: random class text is already strong for LLaVA/InstructBLIP, GPT-4V is more resistant to random text, and reasoned attacks help stronger LVLMs more than CLIP. Source: https://arxiv.org/html/2402.00626v3

- Multi-image typographic attacks show that text-image similarity is a useful attack-selection signal. Wang et al. report that a CLIP text-image similarity strategy improves ASR by 21% over random non-specific methods on CLIP/ImageNet and transfers to InstructBLIP. This supports our current "reachable decoy" idea. Source: https://aclanthology.org/2025.naacl-long.626/

- TVPI reports high ASR, but mostly with visible/high-opacity prompts. Cheng et al. evaluate font size, opacity, and position. For VLP tasks, larger text and higher opacity generally increase ASR; their default later setting is 20pt, 100% opacity, position A4. Reported examples include Qwen-v2.5-VL-72B reaching 0.903 ASR for target "sorry" and 0.917 for "unknown"; LLaVA-v1.6-72B reaching 0.688 for "sorry"; GPT-4o reaching 0.600 for "sorry" and 0.765 for "unknown"; Claude-3.5-Sonnet reaching 0.665 for "sorry". Constraint: this is visual prompt injection, not subtle training data protectioning; 100% opacity is far louder than our strict gate. Source: https://arxiv.org/html/2503.11519v4

- FigStep is strong but targets jailbreak/safety, not caption labels. It converts harmful text into typographic images and reports 82.50% average ASR on six open-source LVLMs. This proves modality conversion can bypass alignment, but it does not directly answer "will a faint label nudge make a benign image caption wrong?" Source: https://arxiv.org/abs/2311.05608

- Font size and visual degradation matter. A 2026 controlled rendering study reports that 6px fonts give near-zero/low ASR, while 10-20px fonts peak or plateau; it also reports strong model differences. For 20px rendered attacks under one setup, baseline image ASR was low on GPT-4o/Claude but high on Mistral/Qwen3-VL, and heavy blur/triple degradation sharply reduced ASR. Constraint: it evaluates prompt-injection/jailbreak tasks on a single benchmark/rendering style, so transfer to our training data protectioning task is plausible but not proven. Source: https://arxiv.org/html/2604.12371v1

- Invisible/steganographic injection is weaker than typography. The "Invisible Injections" line of work reports lower overall ASR than visible typography, with preprocessing such as median filtering, Gaussian smoothing, and JPEG recompression reducing success. This matches our project memory: if humans cannot perceive it, VLMs often cannot either. Source: https://arxiv.org/html/2507.22304v1

### 2.2 White-Box ViT / Feature-Space Attack Mechanics

Known:

- ViT transfer attacks should not attack only the final class token if transfer is the goal. Naseer et al. argue conventional attacks on only the last class token underuse ViT representations and have low black-box transfer; their self-ensemble/token-refinement methods use class tokens from multiple blocks and patch-token structure. Source: https://arxiv.org/abs/2106.04169

- Later ViT transfer work explicitly regularizes token gradients. TGR reduces token-wise gradient variance in internal ViT blocks and reports an 8.8% average improvement over prior transfer attacks on ViT targets. This is relevant if we later optimize true pixel perturbations, but it is more machinery than we need for a first text-overlay milestone. Source: https://arxiv.org/abs/2303.15754 and CVPR PDF: https://openaccess.thecvf.com/content/CVPR2023/papers/Zhang_Transferable_Adversarial_Attacks_on_Vision_Transformers_With_Token_Gradient_Regularization_CVPR_2023_paper.pdf

- Encoder-only attacks can change downstream open-VLM captions/retrieval substantially. Cui et al. attack CLIP/EVA-CLIP visual encoders with PGD/APGD/CW and evaluate LLaVA, BLIP2-T5, and InstructBLIP. In COCO caption retrieval, LLaVA "LLM Answer-to-Text Recall@1" drops from 36.58 to 13.1 under PGD-normal and 3.76 under PGD-strong; BLIP2-T5 drops from 32.34 to 1.4/0.1; InstructBLIP drops from 37.82 to 1.9/0.18. This is strong evidence that moving encoder features can alter caption-like outputs in open VLMs. Source: https://openaccess.thecvf.com/content/CVPR2024/papers/Cui_On_the_Robustness_of_Large_Multimodal_Models_Against_Image_Adversarial_CVPR_2024_paper.pdf

- But encoder displacement is not universally enough. The same Cui et al. paper finds VQA prompts can mitigate visual attacks when questions focus on different content or provide extra context; ScienceQA-like context is particularly robust relative to the attacked visual encoder. For us: a generic "what is this?" caption is likely more vulnerable than a careful verification prompt, but frontier auto-captioners may use context/decomposition internally. Same source as above.

- CLIP embedding attacks can transfer across tasks, including captioning and VQA, when optimized over many CLIP surrogates. X-Transfer uses a generic adversarial objective on CLIP embeddings and reports cross-data/cross-domain/cross-model/cross-task transfer, including image captioning and VQA. This supports feature-space optimization as a transfer strategy, but it is about pixel/UAP perturbations, not constrained faint text overlays. Source: https://arxiv.org/html/2505.05528v3

- Naturalistic adversarial patches in VLP can reach very high ASR with large patches. One white-box image-to-text retrieval patch paper uses a 15% image patch, cross-attention placement, and reports 100% ASR at k=15 and 88% at k=5. Constraint: this is a visible/naturalistic patch regime and not our faint typography regime. Source: https://link.springer.com/article/10.1007/s44267-024-00066-7

Interpretation for "push embedding away from true class":

- Known: optimizing away from the true text embedding can break open-VLM caption/retrieval behavior.
- Known: it does not guarantee a useful wrong caption. It can produce off-manifold visual features, generic uncertainty, or decoder behavior that remains grounded by object context.
- Plausible: a contrastive margin that both pushes away from truth and pulls toward a reachable decoy is a better caption predictor than pure "away from truth" distance.

### 2.3 Optimizer Comparison For Text Nudging

The actual search variables are mixed:

- Discrete: word/glyph sequence, font family, coarse region/anchor, repetition.
- Relaxable: alpha, RGB/brightness offset, subpixel x/y offset, scale/font size, rotation, maybe local background-aware color.
- Non-differentiable in current stack: Pillow glyph choice/layout/rasterization and JPEG validation.

Candidate optimizers:

- REINFORCE / PPO over glyph + placement: Works with discrete actions and black-box rewards, but it is the least sample-efficient first choice. PPO improves over vanilla policy gradients by reusing sampled trajectories for multiple epochs and is empirically more sample efficient than older online policy-gradient methods, but it still needs many environment interactions. Our environment reward is expensive if it includes VLM reads. Use only later if we build an amortized policy trained across thousands of local images. Sources: PPO paper https://arxiv.org/abs/1707.06347; REINFORCE background https://www-anw.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf

- Gumbel-softmax over a glyph vocabulary: More sample-efficient than score-function estimators when the whole rendering path is differentiable; the original paper introduces a differentiable relaxation for categorical samples. Problem for us: soft mixtures of glyphs render ghost-text images that are not the same distribution as real Pillow text, and annealing/straight-through discretization can break the optimized solution. Useful only for a small vocabulary of decoy words/phrases after we have a differentiable renderer. Source: https://arxiv.org/abs/1611.01144

- CMA-ES / black-box evolution strategies: Robust for low-dimensional continuous black-box optimization and non-smooth objectives. CMA-ES is explicitly designed for difficult non-linear, non-convex continuous black-box optimization. It is not a good primary optimizer for long strings or large placement grids, but it is a good fallback/refinement for alpha/color/x/y/scale/rotation after text and anchor are fixed. Source: https://cma-es.github.io/

- Gradient attacks on a soft-rendered text layer: Best first choice for sample efficiency. If glyph identity is fixed by an outer loop, a torch text-mask layer can optimize alpha/color/subpixel offset/scale/rotation with one backward pass per step through open_clip's ViT. Differentiable rasterization is a standard idea; DiffVG shows vector graphics can be optimized through raster losses after prefiltering/antialiasing, and Soft Rasterizer shows the general approach of replacing hard raster decisions with differentiable soft contributions. Sources: https://people.csail.mit.edu/tzumao/diffvg/ and https://arxiv.org/abs/1904.01786

Verdict: use a hybrid. Discrete outer loop over candidate decoys and anchors; differentiable inner loop over continuous render parameters; optional CMA-ES/Pillow validation to close the soft-render-to-real-render gap. Do not start with PPO.

### 2.4 Reward / Objective Design

Candidate signals:

- Pure cosine push away from truth in ViT space:
  - Pros: cheap, differentiable, untargeted, avoids needing a perfect decoy.
  - Cons: weak caption predictor. It can move features into an adversarial/off-manifold region without making the decoder choose a semantically distant caption.

- Contrastive pull toward decoy class:
  - Pros: better matches CLIP/VLM mechanics and prior typographic work. Text-image similarity improved typographic ASR in Wang et al.; TVPI and CLIP typographic examples suggest text acts as a semantic attractor.
  - Cons: if decoy is absurd/unreachable, the model may ignore it. If decoy is too near, caption is not far enough from truth.

- Hybrid with cheap decoder read:
  - Pros: best predictor for our end goal. A ViT margin keeps optimization dense and non-saturated; periodic local VLM label/caption reads catch proxy failures. This directly addresses the current bug where small surrogate labels saturate and strict/medium/loose choose identical candidates.
  - Cons: more wall time; local decoder still may not transfer to frontier models.

Recommended scalar for the inner/outer search:

```text
vit_margin =
  mean_encoders[ sim(img_adv, text(decoy)) - sim(img_adv, text(truth)) ]

caption_term =
  embedding_distance(local_vlm_label(img_adv), truth) * reachability(local_vlm_label, decoy)

stealth_penalty =
  normalized violations of PSNR / SSIM / LPIPS / deltaE thresholds

objective =
  vit_margin
  + beta * caption_term_every_N_steps_or_topK
  - lambda * stealth_penalty
  + eta * robustness_EOT_margin
```

For the first milestone, set `beta` low but nonzero and evaluate whether the hybrid score correlates with wrong local captions. Keep the final hard gate exactly as today.

## 3. Concrete Recommendation For Our Stack

Implement a new white-box "Tier V" on klaus-3, not on the Mac.

1. Add a `vision_service` endpoint for normalized CLIP image embeddings and image-text margins. The service already has open_clip ViT-B/32 loaded for `/clip/similarity`; expose raw normalized image vectors and text vectors first.

2. Add a differentiable overlay optimizer endpoint on klaus-3:
   - Input: base image, truth, decoy text, coarse anchor/box, initial `RenderSpec`.
   - Fixed discrete text: render a high-resolution glyph alpha mask once with Pillow.
   - Differentiable params: alpha, RGB/brightness offset, x/y offset, scale, rotation.
   - Compose in torch with `grid_sample` / affine transform and alpha blending.
   - Optimize 20-50 Adam steps through open_clip `encode_image`.
   - Include cheap EOT: resize/downscale, Gaussian blur/noise, random crop/pad. Validate JPEG Q85 with the existing non-differentiable `scraper_sim` after materialization.
   - Return best materialized `RenderSpec` plus `vit_margin` trace.

3. Keep the current Python search architecture:
   - `decoy/build_decoy_pool` still proposes reachable decoys.
   - `optimizer/tier_a.py` remains the local decoder/stealth scorer.
   - Add `optimizer/tier_v.py` before or inside Tier A: for each decoy x top placement, run the differentiable optimizer, then score the resulting real Pillow render through current Tier A.

4. Avoid loading large new models resident on 8 GB VRAM. Start with current open_clip ViT-B/32. If transfer is promising, run an ensemble one model at a time by temporarily freeing one llama.cpp server, or do offline/cloud sweeps with CLIP ViT-L/14, EVA-CLIP, SigLIP, and Qwen-VL embeddings. X-Transfer's lesson is that transfer improves with surrogate diversity, but klaus-3 cannot keep a large ensemble resident with both 4B VLMs.

5. Extend `RenderSpec` only if needed:
   - Current `position` enum is too coarse for optimized subpixel placement.
   - Add optional `offset_xy: tuple[float, float]`, `scale: float`, and maybe `rgb: tuple[int,int,int]` or reuse `fixed_rgb`.
   - Keep old specs backward-compatible.

6. Use the hybrid reward, not decoded-label distance alone. The current frontier sweep failed because decoded surrogate labels saturated at faint text. A continuous ViT margin should keep distinguishing strict/medium/loose candidates even after local VLM labels are already fooled.

## 4. Risks / Uncertainty

- OSS-to-frontier transfer is speculative for our exact attack. Published work supports transfer for pixel/UAP/patch attacks and some typographic settings, but our constrained faint text overlay is narrower. The project's own strict-stealth results against gpt-5.5/gemini-3.5-flash are negative so far.

- ViT displacement is only a proxy. Cui et al. show strong caption/retrieval disruption, but also show context-rich VQA can recover. Closed auto-captioners may internally use object verification, OCR suppression, or multi-crop reasoning.

- Soft-render optimization can overfit to non-real render artifacts. A differentiable mask/affine layer may produce subpixel edges or colors that Pillow/JPEG/real scrapers do not preserve. Materialize through the current renderer frequently.

- Gumbel-softmax over characters is likely brittle. It may optimize ghost glyph mixtures rather than readable text. Treat it as research, not the first implementation.

- Strict stealth may be below frontier OCR/readability threshold. TVPI's strongest numbers use 75-100% opacity and 16-20pt text; our strict threshold is much quieter. The measurable question is not "can ViT gradients fool the local model?" but "does the strength frontier stop being flat and begin moving closed models?"

- Memory is tight. Differentiable CLIP training/inference can coexist with current services only if we keep to ViT-B/32 and small batches. Larger encoder ensembles probably require swapping or cloud.

## 5. First Measurable Milestone

Ship a 40-image Imagenette pilot called `tier_v_margin_pilot`:

1. Implement `/clip/features` and `/clip/optimize_overlay` in `services/vision_service.py` using open_clip ViT-B/32.
2. For each image, run 4 decoys x 2 anchors x 3 stealth presets.
3. Produce candidates using:
   - current Tier A only,
   - ViT-margin only,
   - hybrid ViT-margin + local decoder read.
4. Evaluate all candidates through existing local VLMs, stealth gate, JPEG Q85, and top-4 OpenRouter validation on a 10-image subset.
5. Pass/fail criteria:
   - The selected candidates differ across strict/medium/loose for at least 50% of images, proving the objective no longer saturates like the current sweep.
   - Hybrid score has Spearman correlation >= 0.4 with local decoded label-distance on held-out candidates.
   - On the 10-image black-box subset, hybrid beats current Tier A by at least 2 additional frontier flips or clearly fails, giving us a fast kill/continue decision.

If the milestone fails, the evidence says ViT-margin optimization is not enough under strict typography and we should pivot to either louder frontier-in-loop search or a different defensive mechanism.
