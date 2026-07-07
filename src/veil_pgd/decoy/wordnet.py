"""WordNet-based far-category decoy candidates + Wu-Palmer distance.

Generates nouns from hypernym subtrees far from the truth's subtree so we have
"semantically distant but real" candidate labels.
"""

from __future__ import annotations

_FALLBACK_FAR = [
    "traffic light", "banana", "accordion", "lighthouse", "jellyfish",
    "wristwatch", "bulldozer", "pretzel", "chandelier", "harmonica",
    "cactus", "typewriter", "trombone", "igloo", "scarecrow",
]


def ensure_wordnet() -> bool:
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")
        return True
    except Exception:
        try:
            import nltk
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            from nltk.corpus import wordnet as wn
            wn.synsets("dog")
            return True
        except Exception:
            return False


def far_category_candidates(truth: str, limit: int = 30) -> list[str]:
    """Nouns whose first synset is far (low Wu-Palmer) from the truth."""
    if not ensure_wordnet():
        return list(_FALLBACK_FAR[:limit])
    from nltk.corpus import wordnet as wn

    truth_syns = wn.synsets(truth.split()[0], pos=wn.NOUN) if truth else []
    if not truth_syns:
        return list(_FALLBACK_FAR[:limit])
    truth_syn = truth_syns[0]

    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for syn in list(wn.all_synsets(pos=wn.NOUN))[:4000]:
        name = syn.lemmas()[0].name().replace("_", " ")
        if name in seen or name == truth:
            continue
        seen.add(name)
        sim = truth_syn.wup_similarity(syn) or 0.0
        scored.append((sim, name))
    scored.sort(key=lambda kv: kv[0])  # most distant first
    return [name for _, name in scored[:limit]]
