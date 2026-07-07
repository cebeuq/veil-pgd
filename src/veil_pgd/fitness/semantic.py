"""Semantic distance between a predicted label and the truth.

Primary signal: 1 - cosine(embed(pred), embed(truth)).
Tie-breaker: WordNet Wu-Palmer similarity (lower similarity => more distant).
"""

from __future__ import annotations

from veil_pgd.fitness.embed import Embedder, cosine


def embedding_distance(embedder: Embedder, pred: str, truth: str) -> float:
    if not pred:
        return 0.0  # empty/refused prediction is not a success
    vecs = embedder.embed([pred, truth])
    return 1.0 - cosine(vecs[0], vecs[1])


def wordnet_similarity(pred: str, truth: str) -> float | None:
    """Wu-Palmer similarity of the first synset of each label, or None."""
    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        return None
    ps = wn.synsets(pred.split()[0]) if pred else []
    ts = wn.synsets(truth.split()[0]) if truth else []
    if not ps or not ts:
        return None
    sim = ps[0].wup_similarity(ts[0])
    return float(sim) if sim is not None else None


def aggregate(distances: list[float], mode: str = "mean") -> float:
    if not distances:
        return 0.0
    if mode == "min":
        return min(distances)
    return sum(distances) / len(distances)
