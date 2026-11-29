"""
common/e4_2_data.py — Parsing helpers for the E4.2 GeoQA+ splits.

GeoQA+ rows in Xkev/LLaVA-CoT-100k look like:

    human: "As shown in the figure, ... the measure of ∠BAC is ( )\\nA. 30°\\nB. 35°\\nC. 40°\\nD. 45°"
    gpt  : "<SUMMARY>…</SUMMARY> <CAPTION>…</CAPTION> <REASONING>…</REASONING> <CONCLUSION> C. </CONCLUSION>"

Conclusions come in three shapes, all handled here:
    letter only        "C", "C.", "(C)", "The answer is: C."
    letter + value     "B. 50°", "A. 3√{14}", "B. \\(\\frac{5}{3}\\)"
    value only         "12", "50°", "\\(\\frac{5}{3}\\)"   → matched to the option text

`label_from_conclusion` turns one into a choice letter, or returns None with a
reason, so dropped rows can be counted and inspected. Task 2's reward
functions reuse `normalise_value` so training and labelling agree.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

LETTERS = "ABCDE"

# A choice line: "A. 30°", "(B) 35", "C: 40°", "D）45°"
_CHOICE_LINE = re.compile(r"^\s*\(?([A-E])\s*[\.\):：）]\s*(.*?)\s*$")

# Units / decorations that don't change an answer's value
_UNIT = re.compile(
    r"(cm²|cm\^\{?2\}?|mm²|m²|m\^\{?2\}?|km|cm|mm|meters?|metres?|units?|square|m)"
    r"(?=$|[\s,.;)])"
)


def image_prefix(image_path: str) -> str:
    """Top-level folder of a LLaVA-CoT image path ("geoqa+/images/9435.png" → "geoqa+")."""
    return str(image_path).split("/", 1)[0]


def parse_choices(question: str) -> List[str]:
    """
    Option texts in letter order, from lines like "A. 30°".
    Returns [] unless the letters found are exactly A, B, C, … in order (≥ 2).
    """
    letters, texts = [], []
    for line in question.splitlines():
        m = _CHOICE_LINE.match(line)
        if m:
            letters.append(m.group(1))
            texts.append(m.group(2))
    if len(letters) >= 2 and "".join(letters) == LETTERS[: len(letters)]:
        return texts
    return []


def first_conclusion(text: str) -> Optional[str]:
    """Content of the first <CONCLUSION> block (an unterminated block runs to the end)."""
    m = re.search(r"<CONCLUSION>(.*?)(?:</CONCLUSION>|$)", text or "", re.S)
    return m.group(1).strip() if m else None


def normalise_value(s: str) -> str:
    """
    Canonical form of an answer value for equality tests:
    LaTeX wrappers and \\frac/\\sqrt unified, degree signs and units removed,
    whitespace dropped, numbers canonicalised ("40.0" → "40").
    """
    s = str(s).strip().lower()
    for tok in ("\\(", "\\)", "\\[", "\\]", "$"):
        s = s.replace(tok, "")
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = s.replace("\\sqrt", "√").replace("\\pi", "π").replace("\\circ", "°")
    s = re.sub(r"√\{([^{}]*)\}", r"√\1", s)
    s = re.sub(r"\^\{?°\}?", "°", s)
    s = s.replace("°", "").replace("degrees", "").replace("degree", "")
    s = _UNIT.sub("", s)
    s = re.sub(r"\s+", "", s).rstrip(".;,")
    # drop parentheses around a single token: (5)/(3) → 5/3
    s = re.sub(r"\(([0-9a-z√π.]+)\)", r"\1", s)
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        s = ("%.10f" % float(s)).rstrip("0").rstrip(".")
        if s in ("-0", ""):
            s = "0"
    return s


# "C", "C.", "(C)", "C. 50°", "The answer is: C.", "Answer: (B) 35°"
_LEADING_LETTER = re.compile(
    r"^\s*(?:(?i:the\s+)?(?i:correct\s+)?(?i:answer|option|choice)\s*(?i:is)?\s*[:：]?\s*)?"
    # after the letter: end, punctuation, or whitespace NOT followed by a lowercase
    # word — so "A ladder 2.5 m long…" is prose, not answer A
    r"\(?([A-E])\)?(?=$|[.,:;)：]|\s+(?![a-z]))[\s.,:;)：]*(.*)$",
    re.S,
)


# "answer is: B", "choose C", "option (D)" anywhere in a sentence
_NAMED_LETTER = re.compile(
    r"(?i:answer\s*(?:is)?|choose|select|option|choice)\s*[:：]?\s*\(?([A-E])\)?(?![A-Za-z])"
)
# a numeric answer value inside prose: 40°, 3√{14}, 2.5, \frac{5}{3}, 12π
_VALUE_TOKEN = re.compile(
    r"\\frac\{[^{}]*\}\{[^{}]*\}|-?\d+(?:\.\d+)?(?:√\{?\d+\}?)?π?°?|√\{?\d+\}?π?"
)


def label_from_conclusion(conclusion: Optional[str], choices: List[str]) -> Tuple[Optional[str], str]:
    """
    Map a CONCLUSION to a choice letter.

    Returns (letter, "ok") or (None, reason) with reason in
    no_conclusion | empty_conclusion | no_choices | letter_out_of_range |
    letter_value_conflict | value_matches_no_option | value_ambiguous.
    """
    if conclusion is None:
        return None, "no_conclusion"
    c = conclusion.strip()
    if not c:
        return None, "empty_conclusion"
    if not choices:
        return None, "no_choices"
    opts = [normalise_value(o) for o in choices]

    m = _LEADING_LETTER.match(c)
    if m:
        letter, rest = m.group(1), m.group(2).strip()
        idx = LETTERS.index(letter)
        if idx >= len(choices):
            return None, "letter_out_of_range"
        if rest:
            nv = normalise_value(rest)
            # A stated value that is exactly a *different* option contradicts the letter
            if nv != opts[idx] and nv in opts:
                return None, "letter_value_conflict"
        return letter, "ok"

    # A sentence that names the letter: "…, so the answer is: B." / "Therefore, choose C."
    named = _NAMED_LETTER.findall(c)
    if named:
        letter = named[-1]
        if LETTERS.index(letter) >= len(choices):
            return None, "letter_out_of_range"
        return letter, "ok"

    # Value only: the whole text, the part after a final ':' / '=' ("AC = 24"),
    # or the last value in a sentence ("…the measure of ∠OCD is 40°.")
    candidates = [c] + [c.rsplit(sep, 1)[1] for sep in (":", "=", "：") if sep in c]
    values = _VALUE_TOKEN.findall(c)
    if values:
        candidates.append(values[-1])
    for cand in candidates:
        nv = normalise_value(cand)
        hits = [i for i, o in enumerate(opts) if o == nv]
        if len(hits) == 1:
            return LETTERS[hits[0]], "ok"
        if len(hits) > 1:
            return None, "value_ambiguous"
    return None, "value_matches_no_option"
