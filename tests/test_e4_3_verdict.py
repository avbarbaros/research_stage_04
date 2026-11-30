"""Tests for the pre-registered E4.3 decision rule (docs/E4_3_PLAN.md)."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

if importlib.util.find_spec("torch") is None:          # common.config imports torch at module level
    sys.modules["torch"] = types.ModuleType("torch")

from E4_3_report import guardrail, verdict  # noqa: E402


def _p(delta, lo, hi, p=0.5):
    return {"delta": delta, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p}


@pytest.mark.parametrize("primary, expected", [
    (_p(0.06, 0.02, 0.10, 0.01), "Cold start helps"),
    (_p(0.01, -0.03, 0.05), "No measurable benefit of the cold start"),
    (_p(-0.06, -0.10, -0.02, 0.01), "RL-only is better"),
    (_p(0.02, 0.003, 0.04, 0.04), "Positive but below"),
    (_p(0.05, 0.001, 0.09, 0.08), "Positive but below"),
])
def test_primary_rule(primary, expected):
    assert verdict(primary).startswith(expected)


def test_guardrail_wording():
    assert guardrail(_p(-0.04, -0.07, -0.01)).startswith("confirmed drop")
    assert "drops larger than 2.5 pts are ruled out" in guardrail(_p(0.0, -0.025, 0.03))
    assert guardrail(_p(0.03, 0.01, 0.05)).endswith("no drop at all within the CI")
