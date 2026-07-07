# Research Brief — veil-pgd "white-box ViT pivot"

You are one of three parallel research agents. Read this brief plus
`../PROJECT_MEMORY.md` and the plan file `../*.plan.md` (and skim `../src/veil_pgd/`)
before writing anything. Be concrete, skeptical, and cite sources (URLs) for external
claims. If you are unsure or a claim is speculative, SAY SO explicitly. Do not overclaim.

## What the project is
A DEFENSIVE tool. An artist runs it on their own image + true label before posting.
It stamps a faint typographic text overlay so that when an AI scraper later auto-captions
the image with a VLM, the model outputs a label semantically FAR from the truth — poisoning
(image, caption) training pairs.

## Where we are (measured, real)
- Black-box pipeline works end-to-end. Discrete search over rendered text overlays, scored
  by embedding-distance between the VLM's predicted label and the truth. Two-tier optimizer:
  free local surrogate search (Tier A) + sparse paid OpenRouter validation (Tier B).
- Hardware: klaus-3 = single RTX 3070 Laptop, **8 GB VRAM**. Currently hosts two surrogate
  VLMs via **llama.cpp** (`qwen-3.5-4b` :8081, `gemma-4-4b` :8082) + a FastAPI CLIP/embeddings/
  LPIPS service (:8090). GPU ~6.1/8 GB with all three resident. Mac mini = orchestrator only.
- Frontier targets = `openai/gpt-5.5` and `google/gemini-3.5-flash` via OpenRouter (CLOSED,
  no weights/activations).
- KEY RESULT: at imperceptible ("strict") stealth, faint text reliably fools the small local
  VLMs but does NOT fool gpt-5.5 / gemini-3.5-flash. A strict/medium/loose stealth sweep
  returned IDENTICAL picks — because the optimizer maximizes SURROGATE label-distance, and the
  surrogates are already saturated (fully fooled) at faint text, so nothing rewards going louder.

## The proposed pivot (what to research)
White-box, feature-space attack instead of black-box label search:
1. Show an OSS VLM the image; read its **ViT / vision-encoder activations**.
2. Train a model / RL policy that emits a **text nudge** (what to spell, where, how faint)
   whose reward is pushing the ViT embedding AWAY from the true-content direction.
3. Train ONLY on the vision encoders of OSS models (not the full LLM), then HOPE it transfers
   to closed frontier models.

## Cross-cutting questions every agent should keep in mind
- Text rendering is non-differentiable in glyph choice + placement (discrete). Alpha/color can
  be relaxed. What optimizer class actually fits (RL? CMA-ES? Gumbel-softmax over glyphs?
  black-box ES?).
- Does ViT-embedding displacement actually PREDICT a wrong CAPTION from the decoder? Or is it a
  loose proxy that still needs decoder-level validation?
- Transfer OSS->closed is the whole payoff and the training loop can't see it. How real is it?
- Everything must fit/serve on 8 GB VRAM (or run on the Mac CPU / cloud). Be realistic.

## Output
Write your report to the path you are told (research/agentN.md). Structure:
1. TL;DR verdict (2-4 sentences).
2. Findings with citations.
3. Concrete recommendation for OUR stack (models, method, memory, integration points).
4. Risks / where you're uncertain.
5. A first measurable milestone you'd ship.
