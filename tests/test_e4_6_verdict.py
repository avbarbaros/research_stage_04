"""Pre-registered E4.6 verdict rules (docs/E4_6_PLAN.md)."""
import pytest

pytest.importorskip("torch")          # E4_6_report imports common.config, which needs torch
from E4_6_report import guardrail_verdict, near_verdict  # noqa: E402


@pytest.mark.parametrize("d,lo,hi,p,expected", [
    (0.05, 0.01, 0.09, 0.01, "RL gain transfers to new geometry"),
    (0.02, 0.005, 0.04, 0.03, "Positive but below threshold"),      # Δ < 3 pts
    (0.04, 0.001, 0.08, 0.06, "Positive but below threshold"),      # p ≥ 0.05
    (0.02, -0.01, 0.05, 0.2, "No measurable transfer"),
    (-0.05, -0.09, -0.01, 0.01, "Negative transfer"),
])
def test_near_verdict(d, lo, hi, p, expected):
    assert near_verdict(d, lo, hi, p) == expected


def test_guardrail_verdict():
    assert guardrail_verdict(0.01, 0.08) == "Transfer gain"
    assert guardrail_verdict(-0.08, -0.01) == "Confirmed cost"
    assert guardrail_verdict(-0.042, 0.03) == "No detectable change (drops larger than 4.2 pts ruled out)"
