"""
common/stats.py — Paired statistics for E4.2 model comparisons.

All functions take per-item 0/1 correctness for two models (A = reference,
B = candidate) on the SAME items, in the same order.

  paired_bootstrap   Δ = mean(B) − mean(A) with a percentile 95% CI. With
                     `clusters`, whole clusters (e.g. GeoQA+ diagrams, which
                     carry ~1.8 test items each) are resampled, so correlated
                     items are not treated as independent.
  mcnemar_exact      two-sided exact McNemar p from the discordant counts
                     b = A right & B wrong, c = A wrong & B right.
  wilson_ci          Wilson 95% CI of a single proportion.
  detectable_effect  smallest Δ detectable with 80% power at α = 0.05 for the
                     observed bootstrap standard error (≈ 2.8 × SE).

Pure Python (no numpy) so it can be unit-tested anywhere.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Hashable, List, Optional, Sequence, Tuple


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test: P(X ≤ min(b,c)) × 2 for X ~ Binomial(b + c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def discordant(a: Sequence[int], b: Sequence[int]) -> Tuple[int, int]:
    """(A right & B wrong, A wrong & B right)."""
    return (sum(1 for x, y in zip(a, b) if x and not y),
            sum(1 for x, y in zip(a, b) if y and not x))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 0,
                     clusters: Optional[Sequence[Hashable]] = None) -> Dict[str, float]:
    """
    Δ = mean(b) − mean(a), percentile 95% CI and bootstrap SE.
    Item-level resampling by default; cluster-level when `clusters` is given
    (one label per item; Δ of a resample = Σ diffs / Σ items over drawn clusters).
    """
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be non-empty and the same length")
    diffs = [float(y) - float(x) for x, y in zip(a, b)]   # 0/1 outcomes or continuous scores
    delta = sum(diffs) / len(diffs)
    rng = random.Random(seed)

    if clusters is None:
        m = len(diffs)
        stats = [sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n)]
    else:
        if len(clusters) != len(diffs):
            raise ValueError("clusters must have one label per item")
        groups: Dict[Hashable, List[int]] = {}
        for d, g in zip(diffs, clusters):
            groups.setdefault(g, []).append(d)
        sums = [(sum(v), len(v)) for v in groups.values()]
        k = len(sums)
        stats = []
        for _ in range(n):
            s = c = 0
            for _ in range(k):
                ds, dn = sums[rng.randrange(k)]
                s += ds
                c += dn
            stats.append(s / c)

    stats.sort()
    lo, hi = stats[int(0.025 * n)], stats[int(0.975 * n) - 1]
    mean = sum(stats) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in stats) / (n - 1))
    return {"delta": delta, "ci_lo": lo, "ci_hi": hi, "se": se,
            "n_items": len(diffs), "n_clusters": len(set(clusters)) if clusters is not None else len(diffs)}


def detectable_effect(se: float) -> float:
    """Smallest |Δ| detectable with 80% power, two-sided α = 0.05: (1.96 + 0.84) × SE."""
    return 2.8 * se
