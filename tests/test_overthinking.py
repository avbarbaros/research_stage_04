"""Tests for common/overthinking.py (E4.5 early-answer probe and length audit helpers)."""

from common.overthinking import (FRACTIONS, build_prefix, cut_body, difficulty_bin, forced_text,
                                 loo_difficulty, make_probes, reasoning_tokens_est, section_chars,
                                 shorter_wins, split_response, whitespace_token_ends)
from common.rewards import predicted_letter

RESP = ("<SUMMARY> I will use the inscribed angle theorem. </SUMMARY>\n\n"
        "<CAPTION> A circle with center O; A, B, C on the circle. </CAPTION>\n\n"
        "<REASONING> The central angle AOB is 80°. The inscribed angle ACB subtends the same arc. "
        "So ∠ACB = 80° / 2 = 40°. </REASONING>\n\n"
        "<CONCLUSION> C </CONCLUSION>")
CHOICES = ["20°", "30°", "40°", "50°"]


def test_split_response():
    sp = split_response(RESP)
    assert sp.head.endswith("<REASONING>") and sp.head.startswith("<SUMMARY>")
    assert sp.body.strip().startswith("The central angle") and sp.body.strip().endswith("40°.")
    assert sp.sep == "\n\n"
    assert split_response("no tags at all") is None
    assert split_response("<REASONING> cut off by the limit") is None          # unclosed → not probeable
    sp2 = split_response("<CAPTION>c</CAPTION><REASONING> r </REASONING>")      # no CONCLUSION
    assert sp2 is not None and sp2.sep == "\n\n"


def test_full_fraction_reproduces_original_prefix():
    probes = make_probes(RESP, whitespace_token_ends)
    full = [p for p in probes if p["frac"] == 1.0][0]
    assert RESP.startswith(full["prefix"]) and full["prefix"].endswith("<CONCLUSION>")
    assert RESP[len(full["prefix"]):] == " C </CONCLUSION>"


def test_zero_fraction_keeps_no_reasoning():
    p0 = make_probes(RESP, whitespace_token_ends)[0]
    assert p0["frac"] == 0.0 and p0["kept_tokens"] == 0
    assert "<REASONING> </REASONING>\n\n<CONCLUSION>" in p0["prefix"]
    assert "</CAPTION>" in p0["prefix"]                                          # caption kept


def test_cuts_are_monotone_and_on_word_boundaries():
    probes = make_probes(RESP, whitespace_token_ends)
    assert [p["frac"] for p in probes] == list(FRACTIONS)
    kept = [p["kept_tokens"] for p in probes]
    assert kept == sorted(kept) and kept[-1] == probes[-1]["n_tokens"]
    body = split_response(RESP).body
    for p in probes[1:-1]:
        reasoning = p["prefix"].split("<REASONING>")[1].split("</REASONING>")[0]
        assert body.startswith(reasoning.rstrip())                               # a true prefix
        assert reasoning.endswith(" ")                                            # closed cleanly


def test_subword_cut_moves_back_to_whitespace():
    body = " alpha betagamma delta"
    ends = [6, 11, 16, 22]                    # tokens: " alpha", " beta", "gamma", " delta"
    kept, k = cut_body(body, 0.5, ends)       # 2 tokens end mid-word "beta|gamma"
    assert kept == " alpha" and k == 1


def test_build_prefix_handles_empty_cut():
    sp = split_response(RESP)
    assert build_prefix(sp, "", full=False).endswith("<REASONING> </REASONING>\n\n<CONCLUSION>")


def test_forced_text_is_scored_like_a_conclusion():
    assert predicted_letter(forced_text(" C </CONCLUSION>"), CHOICES) == "C"
    assert predicted_letter(forced_text(" 40° </CONCLUSION>"), CHOICES) == "C"
    assert predicted_letter(forced_text(" Let me compute the angle first"), CHOICES) is None


def test_section_chars_and_reasoning_estimate():
    sc = section_chars(RESP)
    assert sc["reasoning"] > sc["caption"] > 0 and sc["total"] > sum(sc[k] for k in ("summary", "caption"))
    est = reasoning_tokens_est({"response": RESP, "n_new_tokens": 100})
    assert 30 < est < 70
    assert reasoning_tokens_est({"response": "free text answer B", "n_new_tokens": 50}) is None


def test_loo_difficulty_and_bins():
    cor = {"a": {"x": 1, "y": 0}, "b": {"x": 1, "y": 0}, "c": {"x": 0, "y": 1}}
    assert loo_difficulty(cor, "c", "x") == 1.0          # the other two got it right
    assert loo_difficulty(cor, "a", "x") == 0.5
    assert difficulty_bin(1.0) == "easy" and difficulty_bin(0.0) == "hard"
    assert difficulty_bin(1 / 3) == difficulty_bin(2 / 3) == difficulty_bin(0.5) == "medium"
    assert difficulty_bin(None) == "n/a"


def test_shorter_wins():
    la = {"i1": 100, "i2": 300, "i3": 200, "i4": 50}
    lb = {"i1": 200, "i2": 100, "i3": 200, "i4": 60}
    ca = {"i1": 1, "i2": 1, "i3": 1, "i4": 1}
    cb = {"i1": 0, "i2": 0, "i3": 0, "i4": 1}           # i4 concordant → ignored
    assert shorter_wins(la, lb, ca, cb) == {"shorter_right": 1, "longer_right": 1, "ties": 1}
