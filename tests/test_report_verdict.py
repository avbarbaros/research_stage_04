"""Tests for the pre-registered verdict rule in E4_2_report.verdict()."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

if importlib.util.find_spec("torch") is None:          # common.config imports torch at module level
    sys.modules["torch"] = types.ModuleType("torch")

from E4_2_report import verdict  # noqa: E402


def _r(delta, lo, hi, p=0.5):
    return {"delta": delta, "ci": {"ci_lo": lo, "ci_hi": hi, "se": 0.02, "n_clusters": 225}, "mcnemar_p": p}


GUARD_OK = {"mathvista": _r(-0.004, -0.025, 0.017), "mmmu": _r(0.01, -0.04, 0.06)}


@pytest.mark.parametrize("primary, expected", [
    (_r(0.06, 0.02, 0.10, p=0.01), "RL helps (pilot)"),
    (_r(0.012, -0.028, 0.055), "No measurable effect"),
    (_r(-0.06, -0.10, -0.02, p=0.01), "RL hurts"),
    (_r(0.025, 0.004, 0.046, p=0.03), "Positive but below"),          # CI excludes 0 but Δ < 3 pts
    (_r(0.04, 0.001, 0.08, p=0.09), "Positive but below"),            # McNemar not significant
])
def test_primary_branches(primary, expected):
    v = verdict({"geoqa_test": primary, **GUARD_OK})
    assert v["final"].startswith(expected)
    assert not v["transfer_cost"]


def test_helps_but_costs_transfer():
    v = verdict({"geoqa_test": _r(0.06, 0.02, 0.10, p=0.01),
                 "mathvista": _r(-0.04, -0.065, -0.015), "mmmu": GUARD_OK["mmmu"]})
    assert v["final"] == "Helps in-domain, costs transfer"
    assert v["guardrails"]["mathvista"].startswith("confirmed drop")


def test_drop_without_primary_gain_keeps_primary_verdict():
    v = verdict({"geoqa_test": _r(0.01, -0.03, 0.05), "mathvista": _r(-0.04, -0.065, -0.015),
                 "mmmu": GUARD_OK["mmmu"]})
    assert v["final"] == "No measurable effect" and v["transfer_cost"]


def test_guardrail_wording_rules_out_large_drops():
    v = verdict({"geoqa_test": _r(0.0, -0.04, 0.04), **GUARD_OK})
    assert "drops larger than 2.5 pts are ruled out" in v["guardrails"]["mathvista"]
    assert v["guardrails"]["mmmu"].startswith("no detectable transfer cost")


def test_missing_guardrail_is_reported():
    v = verdict({"geoqa_test": _r(0.0, -0.04, 0.04)})
    assert v["guardrails"] == {"mathvista": "not evaluated", "mmmu": "not evaluated"}
