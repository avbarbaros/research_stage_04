"""E4.6 transfer-benchmark scorers (common/scoring_logic.py). Ground truths are real
answer formats from Geometry3K, ChartQA, AI2D and POPE test splits."""

import math

import pytest

from common.scoring_logic import (extract_chartqa, extract_geometry3k, extract_yes_no, last_math_value,
                                  math_value, score_ai2d, score_chartqa, score_geometry3k, score_pope)


# ── Geometry3K ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("gt,value", [
    ("48", 48.0), ("7.85", 7.85),
    ("4 \\frac { 4 } { 11 }", 4 + 4 / 11),                       # mixed number
    ("5 \\sqrt { 3 }", 5 * math.sqrt(3)), ("6 \\sqrt 2", 6 * math.sqrt(2)),
    ("\\frac { 17 } { 2 } \\sqrt { 3 }", 8.5 * math.sqrt(3)),
    ("\\frac { 5 } { 3 } \\pi", 5 / 3 * math.pi), ("\\sqrt { 369 }", math.sqrt(369)),
    ("\\frac { 28 \\sqrt 3 } { 3 }", 28 * math.sqrt(3) / 3),      # root inside a fraction
    ("\\frac { 5 \\sqrt { 2 } } { 2 }", 5 * math.sqrt(2) / 2),
])
def test_geometry3k_ground_truths(gt, value):
    assert math_value(gt) == pytest.approx(value)


@pytest.mark.parametrize("gt", ["angles 2,3, 6, and 7", "A D and B E", "\\angle 3 \\cong \\angle Z"])
def test_non_numeric_ground_truths_are_dropped(gt):
    assert math_value(gt) is None


@pytest.mark.parametrize("response,value", [
    ("<CONCLUSION> AC = 48 </CONCLUSION>", 48.0),
    ("<REASONING> r = 26, so 24 and 10 </REASONING><CONCLUSION> 48 </CONCLUSION>", 48.0),   # reasoning ignored
    ("The area is 31.1 cm^2.", 31.1),                               # exponent of the unit ignored
    ("<CONCLUSION>\n\\(5\\sqrt{3}\\)\n</CONCLUSION>", 5 * math.sqrt(3)),
    ("So SR = 4 4/11", 4 + 4 / 11),
    ("x = \\boxed{8.66}", 8.66),
    ("The answer is \\(\\frac{48}{11}\\).", 48 / 11),
    ("AC = 5√3 ≈ 8.66 units", 8.66),
    ("The perimeter is 1,250 m.", 1250.0),
])
def test_geometry3k_extraction(response, value):
    assert extract_geometry3k(response) == pytest.approx(value)


def test_geometry3k_scoring_tolerance():
    md = {"gt_value": 5 * math.sqrt(3)}
    assert score_geometry3k("<CONCLUSION> 8.66 </CONCLUSION>", "5 \\sqrt { 3 }", md)        # rounded
    assert score_geometry3k("<CONCLUSION> 5√3 </CONCLUSION>", "5 \\sqrt { 3 }", md)
    assert not score_geometry3k("<CONCLUSION> 8.9 </CONCLUSION>", "5 \\sqrt { 3 }", md)     # 2.8% off
    assert score_geometry3k("<CONCLUSION> 7.85 </CONCLUSION>", "7.85", {})                  # no gt_value
    assert not score_geometry3k("<CONCLUSION> I cannot tell. </CONCLUSION>", "48", {})
    assert extract_geometry3k("<CONCLUSION> I cannot tell. </CONCLUSION>") is None


def test_last_math_value_none_without_numbers():
    assert last_math_value("no numbers here") is None


# ── ChartQA (relaxed accuracy) ────────────────────────────────────────────────

@pytest.mark.parametrize("response,gt,ok", [
    ("<CONCLUSION> 62% </CONCLUSION>", "62", True),
    ("<CONCLUSION> 0.57 </CONCLUSION>", "0.57", True),
    ("The answer is 0.57.", "0.57", True),
    ("<CONCLUSION> 21 </CONCLUSION>", "21.6", True),                    # within 5%
    ("<CONCLUSION> 20 </CONCLUSION>", "21.6", False),                   # 7.4% off
    ("<CONCLUSION> 1,216 </CONCLUSION>", "1216", True),
    ("<CONCLUSION> In 2014 the value was 17. </CONCLUSION>", "17", True),   # last number of the phrase
    ("<CONCLUSION> 25/24 </CONCLUSION>", "1.058333333", True),            # fraction, 1.6% off
    ("<CONCLUSION> \\(\\frac{25}{24}\\) </CONCLUSION>", "1.058333333", True),
    ("<CONCLUSION> $1,250 </CONCLUSION>", "1250", True),
    ("<CONCLUSION>No, it does not.</CONCLUSION>", "No", True),
    ("<CONCLUSION>Yes</CONCLUSION>", "No", False),
    ("Italy has the highest value.\n\n**Italy**", "Italy", True),
    ("<CONCLUSION>Green line</CONCLUSION>", "green line", True),
    ("<CONCLUSION>The U.S.</CONCLUSION>", "U.S.", True),
    ("<CONCLUSION>Mexico</CONCLUSION>", "Italy", False),
    ("<CONCLUSION> Democrat (scores 60 to 100) </CONCLUSION>", "Democrat (scores 60 to 100)", True),
])
def test_chartqa(response, gt, ok):
    assert score_chartqa(response, gt, {}) is ok


def test_chartqa_no_answer():
    assert extract_chartqa("<CONCLUSION> unclear </CONCLUSION>", "14") is None


# ── AI2D ──────────────────────────────────────────────────────────────────────

MD = {"choices": ["4th quarter", "1st quarter", "3rd quarter", "none of the above"]}


@pytest.mark.parametrize("response,ok", [
    ("<CONCLUSION> C. 3rd quarter </CONCLUSION>", True),
    ("<CONCLUSION> C </CONCLUSION>", True),
    ("<CONCLUSION> 3rd quarter </CONCLUSION>", True),                   # option text → letter
    ("The answer is C.", True),
    ("<REASONING> not B </REASONING><CONCLUSION> A </CONCLUSION>", False),
])
def test_ai2d(response, ok):
    assert score_ai2d(response, "C", MD) is ok


# ── POPE ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("response,answer", [
    ("<CONCLUSION> No, there is no snowboard. </CONCLUSION>", "no"),
    ("<CONCLUSION>Yes</CONCLUSION>", "yes"),
    ("Yes, there is a backpack in the image.", "yes"),
    ("Looking at the image, I see a table.\nTherefore, there is no dog in the image.", "no"),
    ("<REASONING> no dogs, yes a cat </REASONING><CONCLUSION> Yes, a cat is visible. </CONCLUSION>", "yes"),
    ("I see a cat and a sofa.", None),
])
def test_pope(response, answer):
    assert extract_yes_no(response) == answer
    if answer:
        assert score_pope(response, answer, {})
