"""
common/rewards.py — Rule-based rewards for E4.2 GRPO on GeoQA+ (multiple choice).

One definition of "correct" is shared by the RL reward, the GeoQA+ test
scorer (E4_2_eval.py) and the split labels (E4_2_build_splits.py): the
answer is read from the CONCLUSION block with the same parser that produced
the labels, `common.e4_2_data.label_from_conclusion`.

Policy decisions (each covered by tests/test_rewards.py):
  • The LAST <CONCLUSION> block counts (consistent with scoring_logic's
    _answer_region); an unterminated one, cut off by max tokens, still counts.
  • No CONCLUSION block → not correct. The model must state its answer in the
    format it was trained on; free text is not searched for a letter.
  • An answer that names several options ("A or B") maps to no letter → 0.
  • A letter that contradicts its own stated value ("C. 3" when C is 4) → 0.
  • format_ok: SUMMARY, CAPTION, REASONING, CONCLUSION each opened and closed
    exactly once, in that order, with a non-empty CONCLUSION. A second
    CONCLUSION therefore fails the format reward even if accuracy counts it.

TRL calls reward functions as f(prompts=..., completions=..., **dataset_columns)
and expects one float per completion; dataset columns (gt, choices) arrive as
lists aligned with the completions.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence

from common.e4_2_data import label_from_conclusion, normalise_value

TAGS = ("SUMMARY", "CAPTION", "REASONING", "CONCLUSION")

# Same tag grammar as scoring_logic._answer_region, made explicit here
_CONCLUSION_BLOCKS = re.compile(r"<CONCLUSION>(.*?)(?:</CONCLUSION>|$)", re.S)


def normalise_answer(s: str) -> str:
    """Canonical answer value (degree signs, units, LaTeX, number formats unified)."""
    return normalise_value(s)


def extract_conclusion(text: str) -> Optional[str]:
    """Content of the LAST <CONCLUSION> block (unterminated allowed); None if absent."""
    blocks = _CONCLUSION_BLOCKS.findall(text or "")
    return blocks[-1].strip() if blocks else None


# "A, B" / "A or B" / "(A)/(C)" / "B and D": several options named → hedge
_HEDGE = re.compile(
    r"^\s*\(?[A-E]\)?\s*(?:[,/;&]|\bor\b|\band\b)\s*\(?[A-E]\)?(?![A-Za-z])"
)


def predicted_letter(text: str, choices: Sequence[str]) -> Optional[str]:
    """Choice letter stated in the response's CONCLUSION, or None (absent, unparsable, hedged)."""
    conclusion = extract_conclusion(text)
    if conclusion is not None and _HEDGE.match(conclusion):
        return None
    letter, _ = label_from_conclusion(conclusion, list(choices or []))
    return letter


def is_correct(text: str, gt: str, choices: Sequence[str]) -> bool:
    """True iff the response's CONCLUSION maps to the ground-truth letter."""
    return predicted_letter(text, choices) == str(gt).strip().upper()


def predicted_letter_lenient(text: str, choices: Sequence[str]) -> Optional[str]:
    """
    Choice letter for models that may answer in free text (e.g. the Instruct
    model, which never writes a CONCLUSION block). Used only to compare the
    Instruct model with SFT / GRPO on GeoQA+; the RL reward and the
    pre-registered endpoint use the strict `predicted_letter`.

      1. A <CONCLUSION> block exists → exactly the strict rule.
      2. Otherwise, from the free text, in order:
         a. an explicit final letter: "the answer is (B)", "\\boxed{B}", "**C**",
            "(C)", a response that starts/ends with a letter (last match wins);
         b. a boxed value mapped to its option ("\\boxed{50^\\circ}" → "50°");
         c. the value or letter on the last non-empty line, mapped to its option
            ("Therefore, ∠BOC = 50°." → the option reading 50°).
      No answer → None. Hedges in a CONCLUSION still get None (rule 1).
    """
    from common.scoring_logic import _extract_boxed, _extract_choice_letter

    choices = list(choices or [])
    if extract_conclusion(text) is not None:
        return predicted_letter(text, choices)
    text = text or ""
    letter = _extract_choice_letter(text, None)            # (a) letters only, no option-text guessing
    if letter is not None:
        return letter if letter in "ABCDE"[: len(choices)] else None   # letter beyond the options → no answer
    boxed = _extract_boxed(text)
    if boxed:
        letter, _ = label_from_conclusion(boxed, choices)   # (b)
        if letter:
            return letter
    lines = [l.strip().strip("*").strip() for l in text.splitlines()]
    lines = [l for l in lines if l and l not in ("\\]", "\\[", "$$")]
    if lines:
        letter, _ = label_from_conclusion(lines[-1], choices)  # (c)
        return letter
    return None


def is_correct_lenient(text: str, gt: str, choices: Sequence[str]) -> bool:
    """True iff `predicted_letter_lenient` gives the ground-truth letter."""
    return predicted_letter_lenient(text, choices) == str(gt).strip().upper()


def format_ok(text: str) -> bool:
    """Four tags, each opened and closed once, in order, with a non-empty CONCLUSION."""
    text = text or ""
    pos = 0
    for tag in TAGS:
        if text.count(f"<{tag}>") != 1 or text.count(f"</{tag}>") != 1:
            return False
        start, end = text.find(f"<{tag}>"), text.find(f"</{tag}>")
        if start < pos or end < start:
            return False
        pos = end
    return bool(extract_conclusion(text))


# ── TRL wrappers ──────────────────────────────────────────────────────────────

def _completion_text(c: Any) -> str:
    """Plain text of a TRL completion: a string, or a conversational message list."""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        c = [c]
    parts: List[str] = []
    for msg in c or []:
        content = msg.get("content", "") if isinstance(msg, dict) else msg
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):      # [{"type": "text", "text": ...}, ...]
            parts.extend(p.get("text", "") for p in content if isinstance(p, dict))
    return "".join(parts)


def accuracy_reward(completions: List[Any], gt: List[str], choices: List[List[str]],
                    **kwargs) -> List[float]:
    """1.0 if the completion's CONCLUSION names the correct option, else 0.0."""
    return [float(is_correct(_completion_text(c), g, ch))
            for c, g, ch in zip(completions, gt, choices)]


def accuracy_reward_lenient(completions: List[Any], gt: List[str], choices: List[List[str]],
                            **kwargs) -> List[float]:
    """1.0 if the completion names the correct option, read leniently (E4.3 RL-only:
    the strict rule when a CONCLUSION block exists, else the free-text final answer)."""
    return [float(is_correct_lenient(_completion_text(c), g, ch))
            for c, g, ch in zip(completions, gt, choices)]


def format_reward(completions: List[Any], **kwargs) -> List[float]:
    """1.0 if the completion follows the four-tag LLaVA-CoT format, else 0.0."""
    return [float(format_ok(_completion_text(c))) for c in completions]
