"""Tests for common/grounding.py (E4.4 grounding-consistency metric and reward).

Texts are real GeoQA+ questions / GPT-4o reference captions from LLaVA-CoT-100k,
or close paraphrases of them.
"""

import pytest

from common.grounding import (closure, extract_caption, extract_entities, f_beta,
                              grounding_reward, question_stem, score_caption, score_response)

Q_RIGHT = ("In the right triangle ABC, ∠C = 90°, point D is a point on AC, DE ⊥ AB at point E, "
           "AB = 10, BC = 6, DE = 2.4, then the length of AD is ()\nA. 1.2\nB. 3\nC. 4\nD. 5")
REF_RIGHT = ("The image shows right triangle ABC with ∠C = 90°. Point D is on segment AC, and DE is "
             "perpendicular to AB at point E. Measurements are given as AB = 10, BC = 6, and DE = 2.4.")

Q_CIRCLE = ("In the figure, in circle O, AC is parallel to OB, ∠BAO = 25°, then the degree measure "
            "of ∠BOC is ()\nA. 25°\nB. 50°\nC. 60°\nD. 80°")
REF_CIRCLE = ("The image shows a circle with center O. Three points A, B, and C are on the circumference, "
              "forming a triangle ABC. The line segment AC is parallel to OB. The angle ∠BAO is marked as 25°.")


# ── extraction ────────────────────────────────────────────────────────────────

def test_question_stem_drops_options():
    stem = question_stem(Q_RIGHT)
    assert "1.2" not in stem and "A. " not in stem
    assert "val:1.2" not in extract_entities(stem)        # option values never count as support


def test_kinds_and_normalisation():
    e = extract_entities("In △ABC, ∠ACB = 90°, AD = DB, CD = 4, circle O, MN ∥ BC")
    assert {"poly:ABC", "ang:C:AB", "seg:AD", "seg:BD", "seg:CD", "circ:O", "seg:MN",
            "kw:parallel", "val:90", "val:4", "pt:A", "pt:O"} <= e
    assert extract_entities("segment BA") >= {"seg:AB"}                  # unordered
    assert "ang:B:AC" in extract_entities("∠CBA") and "ang:B:AC" in extract_entities("angle ABC")


def test_latex_is_read():
    e = extract_entities(r"\( \triangle ABC \) with \( \angle A = 60^\circ \), \( \overline{BC} = 6 \), "
                         r"\( AB \parallel CD \), ratio \( \frac{3}{2} \)")
    assert {"poly:ABC", "ang:A", "val:60", "seg:BC", "val:6", "kw:parallel", "val:1.5"} <= e
    assert not any(x in e for x in ("ang:", "poly:", "seg:"))           # no empty keys


def test_units_and_degrees_unified():
    a = extract_entities("∠A = 50°, AB = 2.5 cm")
    b = extract_entities("angle A measures 50 degrees and AB is 2.50 units")
    assert {"val:50", "val:2.5"} <= a and {"val:50", "val:2.5"} <= b


def test_words_are_not_point_labels():
    e = extract_entities("The right angle at ∠ACB. The triangles are congruent. A circle is drawn.")
    assert "ang:C:AB" in e
    assert all(len(x.split(":", 1)[1]) > 0 for x in e)
    assert "pt:A" not in e or "ang:C:AB" in e      # 'A circle' does not create point A on its own
    assert not any(x.startswith("circ:") for x in e)


def test_numbered_angles_are_not_values():
    e = extract_entities("Angles 1 and 3 are formed by lines a and d; ∠2 = 48°")
    assert {"ang:#1", "ang:#3", "ang:#2", "val:48"} <= e
    assert "val:1" not in e and "val:3" not in e and "val:2" not in e


def test_right_angle_and_perpendicular():
    assert {"kw:right", "val:90"} <= extract_entities("a right triangle ABC")
    assert {"kw:right", "val:90"} <= closure(extract_entities("DE ⊥ AB"))


def test_closure_sides_and_angle_arms():
    c = closure(extract_entities("triangle ABC and ∠DEF"))
    assert {"seg:AB", "seg:BC", "seg:AC", "seg:DE", "seg:EF", "ang:E"} <= c
    c4 = closure(extract_entities("parallelogram ABCD"), ["ABCD"])
    assert {"seg:AB", "seg:BC", "seg:CD", "seg:AD"} <= c4 and "seg:AC" not in c4   # diagonal not implied


# ── scoring ───────────────────────────────────────────────────────────────────

def test_reference_scores_itself_perfectly():
    s = score_caption(REF_RIGHT, Q_RIGHT, REF_RIGHT)
    assert s.precision == 1.0 and s.recall == 1.0 and s.f05 == 1.0 and s.unsupported == []


def test_faithful_paraphrase_scores_high():
    cap = ("Right triangle ABC has its right angle at C. D lies on AC and E on AB, with DE perpendicular "
           "to AB. AB = 10, BC = 6 and DE = 2.4.")
    s = score_caption(cap, Q_RIGHT, REF_RIGHT)
    assert s.precision == 1.0 and s.f05 > 0.9


def test_angle_naming_variants_match():
    s = score_caption("Triangle ABC with ∠ACB = 90°.", Q_RIGHT, None)   # question says ∠C
    assert "ang:C:AB" not in s.unsupported


def test_hallucination_is_flagged():
    cap = ("The image shows a circle with center O and diameter AB. Chord CD is perpendicular to AB, "
           "and ∠ABC = 40°.")
    s = score_caption(cap, Q_RIGHT, REF_RIGHT)
    assert {"circ:O", "kw:diameter", "kw:chord", "seg:CD", "val:40"} <= set(s.unsupported)
    assert s.precision < 0.6


def test_answer_leak_from_options_is_unsupported():
    s = score_caption("∠BAO = 25° and so ∠BOC = 50°.", Q_CIRCLE, REF_CIRCLE)
    assert "val:50" in s.unsupported                      # 50° only appears as an option


def test_reference_caption_extends_support():
    q = "There is a regular pentagon and a square with equal side lengths. If placed as shown, the value of ∠1 is ()"
    ref = "A regular pentagon ABCDE and a square ABFG share side AB; G lies on AE. ∠1 is between AE and AG."
    cap = "Pentagon ABCDE and square ABFG share side AB."
    assert score_caption(cap, q, None).precision < 0.5
    assert score_caption(cap, q, ref).precision == 1.0


def test_minimal_caption_loses_on_recall():
    full = score_caption(REF_RIGHT, Q_RIGHT, REF_RIGHT)
    tiny = score_caption("A triangle ABC.", Q_RIGHT, REF_RIGHT)
    # F0.5 favours precision: a one-line caption keeps ~0.78, clearly below a full one
    assert tiny.precision == 1.0 and tiny.recall < 0.5
    assert tiny.f05 < 0.8 and full.f05 - tiny.f05 > 0.2


def test_missing_or_empty_caption_gives_zero():
    s = score_caption(None, Q_RIGHT, REF_RIGHT)
    assert s.f05 == 0.0 and s.precision is None and not s.has_caption
    e = score_caption("The image shows a geometric figure.", Q_RIGHT, REF_RIGHT)
    assert e.f05 == 0.0 and e.precision is None and e.has_caption


def test_f_beta():
    assert f_beta(1, 1) == 1 and f_beta(0, 0) == 0
    assert f_beta(1.0, 0.5) > f_beta(0.5, 1.0)            # precision weighted more
    assert f_beta(0.8, 0.6) == pytest.approx(1.25 * 0.48 / (0.2 + 0.6))


# ── caption block and TRL wrapper ─────────────────────────────────────────────

def test_extract_caption():
    t = "<SUMMARY>s</SUMMARY>\n<CAPTION> c1 </CAPTION><REASONING>r</REASONING><CAPTION>c2</CAPTION>"
    assert extract_caption(t) == "c1"
    assert extract_caption("<SUMMARY>s</SUMMARY><CAPTION> cut off <REASONING> r") == "cut off"
    assert extract_caption("no tags") is None


def test_score_response_uses_both_captions():
    resp = f"<SUMMARY>x</SUMMARY><CAPTION>{REF_RIGHT}</CAPTION><REASONING>y</REASONING><CONCLUSION>C</CONCLUSION>"
    ref = f"<SUMMARY>x</SUMMARY><CAPTION>{REF_RIGHT}</CAPTION><REASONING>z</REASONING><CONCLUSION>C</CONCLUSION>"
    assert score_response(resp, Q_RIGHT, ref).f05 == 1.0


def test_grounding_reward_trl_shapes():
    comps = [[{"role": "assistant", "content": f"<CAPTION>{REF_RIGHT}</CAPTION>"}],
             "<SUMMARY>no caption</SUMMARY>",
             "<CAPTION>A circle with center O and diameter MN.</CAPTION>"]
    r = grounding_reward(comps, question=[Q_RIGHT] * 3, ref_caption=[REF_RIGHT] * 3)
    assert r[0] == 1.0 and r[1] == 0.0 and r[2] < 0.2
