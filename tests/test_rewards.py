"""Tests for common/rewards.py — run with:  python -m pytest tests/ -q"""

from __future__ import annotations

import pytest

from common.rewards import (
    accuracy_reward,
    extract_conclusion,
    format_ok,
    format_reward,
    is_correct,
    normalise_answer,
    predicted_letter,
)

ANGLES = ["30°", "35°", "40°", "45°"]          # C is correct below


def trace(conclusion: str, summary: str = "s", caption: str = "c", reasoning: str = "r") -> str:
    return (f"<SUMMARY>{summary}</SUMMARY>\n<CAPTION>{caption}</CAPTION>\n"
            f"<REASONING>{reasoning}</REASONING>\n<CONCLUSION>{conclusion}</CONCLUSION>")


# ── answer forms ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("conclusion", [
    "C", " C ", "C.", "\nC\n", "(C)", "C. 40°", "C 40°", "C: 40°",
    "The answer is: C.", "Answer: (C) 40°", "so the answer is C.", "Therefore, choose C.",
])
def test_letter_forms(conclusion):
    assert is_correct(trace(conclusion), "C", ANGLES)


@pytest.mark.parametrize("conclusion", ["B", "(A)", "D. 45°", "The answer is B."])
def test_wrong_letter(conclusion):
    assert not is_correct(trace(conclusion), "C", ANGLES)


def test_letter_with_unit_not_in_options():
    # "B. 5 MPa": the unit is not in the option text; the letter still counts
    assert is_correct(trace("B. 5 MPa"), "B", ["4", "5", "6", "7"])


@pytest.mark.parametrize("conclusion", [
    "40°", "40", "40.0", "40 °", "40 degrees", "∠BAC = 40°", "The measure of ∠BAC is 40°.",
])
def test_option_text_instead_of_letter(conclusion):
    assert is_correct(trace(conclusion), "C", ANGLES)


@pytest.mark.parametrize("pred, options, gt", [
    ("3 cm", ["2 cm", "3 cm", "4 cm", "5 cm"], "B"),
    ("3", ["2cm", "3cm", "4cm", "5cm"], "B"),
    ("10m", ["6 m", "8 m", "10 m", "12 m"], "C"),
    ("18π", ["16π", "18π", "32π", "36π"], "B"),
    ("\\(\\frac{5}{3}\\)", ["\\frac{3}{5}", "\\frac{5}{3}", "2", "3"], "B"),
    ("5/3", ["\\frac{3}{5}", "\\frac{5}{3}", "2", "3"], "B"),
    ("3√{14}", ["9", "12", "3√{14}", "24"], "C"),
    ("3\\sqrt{14}", ["9", "12", "3√{14}", "24"], "C"),
])
def test_units_latex_and_number_forms(pred, options, gt):
    assert is_correct(trace(pred), gt, options)


def test_number_canonicalisation():
    assert normalise_answer("40.0") == normalise_answer("40") == "40"
    assert normalise_answer("40°") == normalise_answer("40 degrees") == "40"
    assert normalise_answer("2.50") == "2.5"
    assert normalise_answer("40") != normalise_answer("4")


def test_value_matching_no_option_is_wrong():
    assert not is_correct(trace("50°"), "C", ANGLES)


def test_letter_contradicting_its_value_is_wrong():
    # C is 40°, but the conclusion says 35° (= option B): contradiction → no answer
    assert predicted_letter(trace("C. 35°"), ANGLES) is None


@pytest.mark.parametrize("conclusion", ["A or C", "C, D", "C/D", "(B) and (C)", "C or D"])
def test_hedging_gets_nothing(conclusion):
    assert predicted_letter(trace(conclusion), ANGLES) is None


def test_letter_inside_prose_is_not_an_answer():
    # "A ladder …" must not be read as option A
    assert predicted_letter(trace("A ladder is 2.5 m long"), ["1", "2", "3", "4"]) is None


# ── tags ──────────────────────────────────────────────────────────────────────

def test_missing_conclusion_is_wrong_even_if_letter_present():
    text = "<SUMMARY>s</SUMMARY><REASONING>so the answer is C</REASONING>"
    assert extract_conclusion(text) is None
    assert not is_correct(text, "C", ANGLES)
    assert not format_ok(text)


def test_no_tags_at_all():
    assert not is_correct("The answer is C.", "C", ANGLES)
    assert not format_ok("The answer is C.")


def test_unterminated_conclusion_counts_for_accuracy_not_format():
    text = "<SUMMARY>s</SUMMARY><CAPTION>c</CAPTION><REASONING>r</REASONING><CONCLUSION> C"
    assert is_correct(text, "C", ANGLES)
    assert not format_ok(text)


def test_two_conclusion_blocks_last_one_counts_and_format_fails():
    text = trace("A") + "\n<CONCLUSION>C</CONCLUSION>"
    assert extract_conclusion(text) == "C"
    assert is_correct(text, "C", ANGLES)
    assert not format_ok(text)
    text2 = trace("C") + "\n<CONCLUSION>A</CONCLUSION>"
    assert not is_correct(text2, "C", ANGLES)


@pytest.mark.parametrize("conclusion", ["", "   ", "\n"])
def test_empty_conclusion(conclusion):
    text = trace(conclusion)
    assert not is_correct(text, "C", ANGLES)
    assert not format_ok(text)


def test_format_ok_cases():
    assert format_ok(trace("C"))
    assert format_ok("  preamble " + trace("C") + " trailing")      # text outside tags is allowed
    wrong_order = ("<CAPTION>c</CAPTION><SUMMARY>s</SUMMARY>"
                   "<REASONING>r</REASONING><CONCLUSION>C</CONCLUSION>")
    assert not format_ok(wrong_order)
    assert not format_ok(trace("C").replace("<CAPTION>c</CAPTION>\n", ""))   # missing tag
    assert not format_ok(trace("C").replace("</REASONING>", ""))             # unclosed tag
    assert not format_ok(trace("C") .replace("<REASONING>r", "<REASONING>r<SUMMARY>"))


# ── TRL wrappers ──────────────────────────────────────────────────────────────

def test_trl_wrappers_plain_and_conversational():
    comps = [
        trace("C"),                                                            # plain string
        [{"role": "assistant", "content": trace("B")}],                        # conversational
        [{"role": "assistant", "content": [{"type": "text", "text": trace("C. 40°")}]}],
        [{"role": "assistant", "content": "no tags, answer C"}],
    ]
    gts = ["C"] * 4
    chs = [ANGLES] * 4
    assert accuracy_reward(completions=comps, gt=gts, choices=chs, prompts=["p"] * 4) == [1.0, 0.0, 1.0, 0.0]
    assert format_reward(completions=comps, prompts=["p"] * 4) == [1.0, 1.0, 1.0, 0.0]
    assert all(isinstance(x, float) for x in accuracy_reward(comps, gts, chs))


# ── lenient scorer (Instruct comparison only) ─────────────────────────────────

from common.rewards import is_correct_lenient, predicted_letter_lenient  # noqa: E402


@pytest.mark.parametrize("text, expected", [
    ("Since ∠BAC is inscribed, it is half of 80°.\nTherefore, the correct answer is C.", "C"),
    ("... so the answer is (C) 40°.", "C"),
    ("Thus ∠BAC = 40°.\n\n**Answer: C**", "C"),
    ("Therefore, the correct option is:\n\\[\n\\boxed{C}\n\\]", "C"),
    ("Therefore, the measure is:\n\\[\n\\boxed{40^\\circ}\n\\]", "C"),
    ("Hence ∠BAC = 40°.", "C"),                       # value on the last line → option C
    ("C", "C"),
    ("First 30°, then 35°, but finally ∠BAC = 45°.", "D"),
])
def test_lenient_free_text(text, expected):
    assert predicted_letter_lenient(text, ANGLES) == expected
    assert is_correct_lenient(text, expected, ANGLES)


@pytest.mark.parametrize("text", [
    "I cannot determine the angle from the figure.",
    "The angle could be 50° or 60°.",                  # no option matches the last line
    "The answer is E.",                                # letter beyond the 4 options
    "",
])
def test_lenient_no_answer(text):
    assert predicted_letter_lenient(text, ANGLES) is None


def test_lenient_equals_strict_when_conclusion_present():
    for c in ["C", "B. 35°", "A or C", "", "40°", "C. 35°"]:
        t = trace(c)
        assert predicted_letter_lenient(t, ANGLES) == predicted_letter(t, ANGLES)
    # a CONCLUSION that cannot be read is NOT rescued from the reasoning text
    t = trace("not sure", reasoning="the answer is C")
    assert predicted_letter_lenient(t, ANGLES) is None
