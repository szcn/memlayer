"""Retrieval metrics for the Memlayer benchmark. Standard library only, Python 3.9+.

Every function takes ranked record ids (best first, duplicates already removed) and the set of
ids labelled relevant for the query. A query with no relevant id (category "irrelevant") is
excluded from recall, precision and nDCG; it only counts for the false automatic recall rate.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def dedupe(ids: Iterable[str]) -> list:
    """Keep the first occurrence of each id (several records of one source collapse)."""
    seen = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def recall_at(ranked: Sequence[str], relevant: Iterable[str], k: int = 5) -> float | None:
    rel = set(relevant)
    if not rel:
        return None
    return len(rel.intersection(ranked[:k])) / len(rel)


def precision_at(
    ranked: Sequence[str],
    relevant: Iterable[str],
    k: int = 3,
    acceptable: Iterable[str] = (),
) -> float | None:
    """Share of the first k results that are relevant. The denominator is k even when fewer
    results came back (an empty slot is not a correct result). Ids in ''acceptable'' (for
    example the superseded version of the right decision) are neither right nor wrong: they
    are taken out of the list before counting."""
    rel = set(relevant)
    if not rel:
        return None
    skip = set(acceptable) - rel
    top = [i for i in ranked if i not in skip][:k]
    return sum(1 for i in top if i in rel) / k


def ndcg_at(ranked: Sequence[str], relevant: Iterable[str], k: int = 5) -> float | None:
    """Binary-gain nDCG."""
    rel = set(relevant)
    if not rel:
        return None
    dcg = sum(1.0 / math.log2(pos + 2) for pos, i in enumerate(ranked[:k]) if i in rel)
    ideal = sum(1.0 / math.log2(pos + 2) for pos in range(min(len(rel), k)))
    return dcg / ideal


def order_respected(ranked: Sequence[str], pairs: Iterable[Sequence[str]]) -> bool | None:
    """For (newer, older) pairs: the newer record is present and, when the older one is present
    too, ranked above it. None when the query has no such pair."""
    pairs = [tuple(p) for p in pairs]
    if not pairs:
        return None
    pos = {i: n for n, i in enumerate(ranked)}
    for newer, older in pairs:
        if newer not in pos:
            return False
        if older in pos and pos[older] < pos[newer]:
            return False
    return True


def false_recall_rate(recalled_counts: Sequence[int]) -> float | None:
    """Share of irrelevant messages for which automatic recall injected at least one record."""
    if not recalled_counts:
        return None
    return sum(1 for n in recalled_counts if n > 0) / len(recalled_counts)


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100). None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    rank = max(1, math.ceil(p / 100.0 * len(s)))
    return s[rank - 1]


def mean(values: Iterable[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None
