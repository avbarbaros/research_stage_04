"""Tests for common/scoring_logic.py — answer extraction on real response shapes."""

from __future__ import annotations

import pytest

from common.scoring_logic import _boxed_value, score_mathvision, score_mathvista, score_mmmu

QUAD = ["$\\text{The area of quadrilateral I is more than the area of quadrilateral II.}$",
        "$\\text{The area of quadrilateral I is less than the area of quadrilateral II.}$",
        "$\\text{The quadrilaterals have the same area and the same perimeter.}$",
        "$\\text{The quadrilaterals have the same area, but the perimeter of I is more.}$",
        "$\\text{The quadrilaterals have the same area, but the perimeter of I is less.}$"]


# ── multiple choice ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("tail, gt, ok", [
    ("Therefore, the correct answer is:\n\\[\n\\boxed{\\text{D}}\n\\]", "D", True),   # MathVision 2620 shape
    ("Therefore, the correct answer is:\n\\[\n\\boxed{\\text{D}}\n\\]", "E", False),
    ("Therefore, the correct choice is \\boxed{C}.", "C", True),                       # MathVision 457
    ("Therefore, the correct answer is:\n(E) None of the cards were not used.", "E", True),  # MathVision 103
    ("so the answer is \\boxed{\\mathrm{B}}", "B", True),
])
def test_mathvision_letters(tail, gt, ok):
    assert score_mathvision("Some reasoning (A) and (B) first.\n" + tail, gt, {"choices": QUAD}) is ok


def test_option_text_with_latex_text_wrapper():
    resp = "The quadrilaterals have the same area and the same perimeter."
    assert score_mathvision(resp, "C", {"choices": QUAD})


def test_mathvista_chinese_multi_choice():
    resp = "…\\[ \\angle BOC = 145^\\circ \\]\n\n因此，正确答案是 (C) 145°。"
    meta = {"question_type": "multi_choice", "answer_type": "text",
            "choices": ["135°", "140°", "145°", "150°"], "precision": None}
    assert score_mathvista(resp, "145°", meta)


@pytest.mark.parametrize("resp, gt, ok", [
    ("Given the options, the closest is:\n\n(B) 0.841 g/cm³\n\nThus, the correct answer is:\n(B) 0.841 g/cm³", "B", True),
    ("Therefore, the correct answer is:\n\n(C) Andy Warhol", "C", True),
    ("The correct answer is:\n(A) 350 units and $34,647.65", "A", True),
    ("<REASONING>(A) is wrong</REASONING><CONCLUSION>B</CONCLUSION>", "B", True),
])
def test_mmmu(resp, gt, ok):
    assert score_mmmu(resp, gt, {"question_type": "multiple-choice"}) is ok


# ── free-form numbers ─────────────────────────────────────────────────────────

FLOAT1 = {"question_type": "free_form", "answer_type": "float", "choices": [], "precision": 1.0}
INT = {"question_type": "free_form", "answer_type": "integer", "choices": [], "precision": None}


@pytest.mark.parametrize("content, value", [
    ("0.0115 \\, \\text{m}", "0.0115"),
    ("12 \\text{ cm}^2", "12"),
    ("\\frac{3}{4}", "0.75"),
    ("x = 5", "5"),
    ("1,000", "1,000"),
    ("42", "42"),
])
def test_boxed_value(content, value):
    assert _boxed_value(content) == value


@pytest.mark.parametrize("resp, gt, meta, ok", [
    ("Thus d is:\n\\[\n\\boxed{0.0115 \\, \\text{m}}\n\\]", "1.2", FLOAT1, False),   # MathVista 1 (wrong: m vs cm)
    ("Thus d is \\boxed{1.2 \\, \\text{cm}}", "1.2", FLOAT1, True),
    ("Therefore, the total volume of the measuring cup is 1000 mL.", "1000", INT, True),  # MathVista 2
    ("the area is \\boxed{12 \\text{ cm}^2}", "12", INT, True),
    ("the area is \\boxed{12 \\text{ cm}^2}", "2", INT, False),
    ("so the ratio is \\boxed{\\frac{3}{4}}", "0.75", {**FLOAT1, "precision": 2}, True),
    ("\\boxed{151}", "150", INT, False),
])
def test_mathvista_free_form(resp, gt, meta, ok):
    assert score_mathvista(resp, gt, meta) is ok


def test_mathvision_numeric_with_units():
    assert score_mathvision("so the answer is \\boxed{6 \\text{ cm}}", "6", {})
    assert not score_mathvision("so the answer is \\boxed{7 \\text{ cm}}", "6", {})
