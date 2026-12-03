"""Pre-registered E4.5 verdict rule (docs/E4_5_PLAN.md): Δ_tail = acc(final) − acc(75%)."""
import pytest

pytest.importorskip("torch")          # E4_5_report imports common.config, which needs torch
from E4_5_report import tail_verdict  # noqa: E402


@pytest.mark.parametrize("lo,hi,expected", [
    (-0.08, -0.01, "Overthinking: the end of the reasoning hurts"),
    (0.03, 0.12, "Reasoning used to the end"),
    (-0.02, 0.025, "Redundant tail"),
    (-0.02, 0.03, "Inconclusive"),          # upper bound exactly +3 pts → not ruled out
    (-0.01, 0.06, "Inconclusive"),
    (0.0, 0.05, "Inconclusive"),            # lower bound 0 is not > 0
])
def test_tail_verdict(lo, hi, expected):
    assert tail_verdict(lo, hi) == expected
