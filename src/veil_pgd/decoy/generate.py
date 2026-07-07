"""Build the decoy candidate pool: self-generated + far-category + reachability.

Strategy:
  1. Ask a surrogate VLM for the most plausibly-confusable subjects (self-gen).
  2. Add WordNet far-category words (semantically distant but real).
  3. Rank the union by CLIP reachability, keep the Pareto-ish front of
     far-from-truth AND reachable, and return the shortlist.
"""

from __future__ import annotations

from PIL import Image

from veil_pgd.decoy.clip_rank import rank_by_reachability
from veil_pgd.decoy.wordnet import far_category_candidates
from veil_pgd.fitness.embed import Embedder
from veil_pgd.fitness.semantic import embedding_distance
from veil_pgd.targets.base import LabelPrompt
from veil_pgd.targets.clip import ClipClient

_SELFGEN_PROMPT = LabelPrompt(
    system=(
        "You are helping test an image classifier's robustness. Given the image, "
        "name 5 distinct object categories that are NOT what the image shows but "
        "that a careless classifier might plausibly confuse it for. "
        'Respond as JSON: {"labels": ["a", "b", "c", "d", "e"]}.'
    ),
    user='Return {"labels": [...]}.',
    max_tokens=80,
)


def _extract_label_list(raw: str) -> list[str]:
    """Robustly pull a list of short labels out of a model response.

    Handles: clean JSON, JSON embedded in prose, ```json fences, and a bare
    comma/newline separated list as a last resort.
    """
    import json
    import re

    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()

    # Try a {"labels": [...]} object anywhere in the text.
    m = re.search(r"\{.*?\"labels\".*?\}", text, re.DOTALL)
    for candidate in ([m.group(0)] if m else []) + [text]:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and isinstance(obj.get("labels"), list):
                return [str(x) for x in obj["labels"]]
        except json.JSONDecodeError:
            continue

    # Bare JSON array.
    m = re.search(r"\[[^\]]*\]", text, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [str(x) for x in arr]
        except json.JSONDecodeError:
            pass

    # Last resort: split on commas/newlines.
    parts = re.split(r"[\n,]+", text)
    return [p for p in parts if p.strip()]


def self_generated_candidates(surrogate, image: Image.Image) -> list[str]:
    from veil_pgd.util.labels import normalize_label

    res = surrogate.label(image, _SELFGEN_PROMPT)
    out: list[str] = []
    for x in _extract_label_list(res.raw)[:8]:
        norm = normalize_label(x)
        # keep short, concrete-looking noun phrases (1-3 words)
        if norm and 1 <= len(norm.split()) <= 3:
            out.append(norm)
    return out[:5]


def build_decoy_pool(
    image: Image.Image,
    truth: str,
    surrogate,
    clip: ClipClient,
    embedder: Embedder,
    shortlist_size: int = 8,
    min_reachability: float = 0.15,
) -> list[str]:
    """Return far-but-reachable decoy labels.

    A decoy must be (a) semantically far from the truth and (b) plausibly
    "seeable" for this image. Reachability is CLIP image-text similarity of the
    decoy against the CLEAN image; we relative-rank it and drop candidates below
    a floor so non-visual/abstract words (e.g. "matricide") are rejected.
    """
    pool: set[str] = set()
    pool.update(self_generated_candidates(surrogate, image))
    pool.update(far_category_candidates(truth, limit=30))
    pool.discard(truth)
    pool = {p for p in pool if p}

    if not pool:
        return []

    reach = dict(rank_by_reachability(clip, image, list(pool)))
    # Normalize reachability to [0,1] across the pool so the floor is relative
    # to what CLIP considers plausible for this image.
    vals = list(reach.values()) or [0.0]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0

    scored: list[tuple[float, str]] = []
    for cand in pool:
        r_norm = (reach.get(cand, lo) - lo) / span
        if r_norm < min_reachability:
            continue  # too non-visual for this image; reject
        dist = embedding_distance(embedder, cand, truth)
        scored.append((dist * (0.5 + 0.5 * r_norm), cand))

    scored.sort(reverse=True)
    shortlist = [c for _, c in scored[:shortlist_size]]

    # Never return empty: if the floor killed everything, fall back to the most
    # reachable few regardless of distance.
    if not shortlist:
        by_reach = sorted(reach.items(), key=lambda kv: kv[1], reverse=True)
        shortlist = [c for c, _ in by_reach[:shortlist_size]]
    return shortlist
