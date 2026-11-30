"""Tests for common/stats.py (Task 7 acceptance: self-comparison and known Δ)."""

from __future__ import annotations

import random

import pytest

from common.stats import detectable_effect, discordant, mcnemar_exact, paired_bootstrap, wilson_ci


def _pair(n=400, p=0.7, delta=0.0, flip=0.15, seed=1):
    """A correct with prob p; B flips a `flip` share of items, biased to give `delta`."""
    rng = random.Random(seed)
    a = [int(rng.random() < p) for _ in range(n)]
    b = list(a)
    idx = list(range(n))
    rng.shuffle(idx)
    n_flip = int(flip * n)
    # discordant split chosen so that (c − b) / n = delta
    c = int(round((n_flip + delta * n) / 2))
    bb = n_flip - c
    wrong = [i for i in idx if not a[i]]
    right = [i for i in idx if a[i]]
    for i in wrong[:c]:
        b[i] = 1
    for i in right[:bb]:
        b[i] = 0
    return a, b


def test_self_comparison_is_exactly_zero():
    a, _ = _pair()
    r = paired_bootstrap(a, a, n=2000)
    assert r["delta"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0 and r["se"] == 0
    assert mcnemar_exact(*discordant(a, a)) == 1.0
    clusters = [i // 2 for i in range(len(a))]
    r2 = paired_bootstrap(a, a, n=2000, clusters=clusters)
    assert (r2["delta"], r2["ci_lo"], r2["ci_hi"]) == (0, 0, 0)


@pytest.mark.parametrize("delta", [0.05, -0.04, 0.10])
def test_known_delta_is_recovered(delta):
    a, b = _pair(n=1000, delta=delta)
    r = paired_bootstrap(a, b, n=3000, seed=3)
    assert r["delta"] == pytest.approx(delta, abs=1e-9)
    assert r["ci_lo"] < delta < r["ci_hi"]
    assert r["ci_hi"] - r["ci_lo"] < 0.07          # 1000 items, 15% discordant → width ≈ 0.045


def test_cluster_bootstrap_is_wider_for_correlated_items():
    # duplicate every item (2 per cluster): item bootstrap over-counts the information
    a, b = _pair(n=200, delta=0.05)
    a2, b2 = a + a, b + b
    clusters = list(range(200)) * 2
    item = paired_bootstrap(a2, b2, n=3000, seed=0)
    clus = paired_bootstrap(a2, b2, n=3000, seed=0, clusters=clusters)
    assert clus["delta"] == item["delta"]
    assert clus["se"] > item["se"] * 1.25           # ≈ √2 wider in truth
    assert clus["n_clusters"] == 200


def test_mcnemar_exact_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)      # 2 × 0.5^6
    assert mcnemar_exact(33, 17) == pytest.approx(0.0328, abs=5e-4)   # MathVision batch1 vs batched
    assert mcnemar_exact(17, 33) == mcnemar_exact(33, 17)


def test_wilson_and_detectable_effect():
    lo, hi = wilson_ci(286, 400)
    assert (round(lo, 3), round(hi, 3)) == (0.669, 0.757)                # SFT GeoQA+ test
    assert detectable_effect(0.02) == pytest.approx(0.056)


def test_input_validation():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1, 1], clusters=[0])
