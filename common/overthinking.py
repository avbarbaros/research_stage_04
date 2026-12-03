"""
common/overthinking.py — E4.5 helpers: early-answer probe construction and length audit.

Early-answer probe (Lanham et al., 2023): take a model's own answer
    <SUMMARY>…</SUMMARY> <CAPTION>…</CAPTION> <REASONING> r₁ r₂ … r_N </REASONING> <CONCLUSION> … </CONCLUSION>
keep everything up to <REASONING>, keep the first ⌊f·N⌉ reasoning tokens (cut moved back
to whitespace so no word is split), close the block and open <CONCLUSION>. The model then
writes only the conclusion. At f = 1 the prefix is the original answer verbatim up to and
including "<CONCLUSION>", so the probe should reproduce the original answer (validity check).

Pure functions only (no torch): token boundaries come from a callable, so tests can use a
whitespace tokenizer and the probe uses the model's tokenizer offsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)

# head = up to and including <REASONING>; body; close tag; separator; <CONCLUSION>
_PARTS = re.compile(r"^(?P<head>.*?<REASONING>)(?P<body>.*?)</REASONING>(?P<sep>\s*)<CONCLUSION>", re.S)
_REASONING_ONLY = re.compile(r"^(?P<head>.*?<REASONING>)(?P<body>.*?)</REASONING>", re.S)


@dataclass
class Split:
    head: str           # "<SUMMARY>…</CAPTION> <REASONING>"
    body: str           # reasoning text, raw (leading/trailing whitespace kept)
    sep: str            # whitespace between </REASONING> and <CONCLUSION> in the original


def split_response(text: str) -> Optional[Split]:
    """Split an answer at its first REASONING block; None if there is no closed block."""
    m = _PARTS.match(text or "")
    if m:
        return Split(m["head"], m["body"], m["sep"])
    m = _REASONING_ONLY.match(text or "")
    if m:                                    # closed reasoning, CONCLUSION missing
        return Split(m["head"], m["body"], "\n\n")
    return None


def whitespace_token_ends(text: str) -> List[int]:
    """Character end offsets of whitespace-separated tokens (tests / fallback)."""
    return [m.end() for m in re.finditer(r"\S+", text)]


def cut_body(body: str, frac: float, token_ends: Sequence[int]) -> Tuple[str, int]:
    """
    Reasoning text kept at fraction `frac`, and the number of tokens it covers.
    token_ends: character end offset of every token of `body` (in order).
    f = 1 keeps the body verbatim; f = 0 keeps nothing; otherwise the cut after
    round(f·N) tokens is moved back to the last whitespace so no word is split.
    """
    n = len(token_ends)
    if frac >= 1.0 or n == 0:
        return body, n
    k = int(round(frac * n))
    if k <= 0:
        return "", 0
    pos = token_ends[k - 1]
    if pos < len(body) and not body[pos].isspace():
        ws = max(body.rfind(" ", 0, pos), body.rfind("\n", 0, pos))
        pos = ws if ws > 0 else pos
    kept = body[:pos].rstrip()
    return kept, sum(1 for e in token_ends if e <= len(kept))


def build_prefix(sp: Split, kept: str, full: bool) -> str:
    """Probe prefix: head + kept reasoning + </REASONING> + separator + <CONCLUSION>."""
    if full:
        body = sp.body
    else:
        trail = sp.body[len(sp.body.rstrip()):] or " "
        lead = sp.body[: len(sp.body) - len(sp.body.lstrip())]
        body = (lead + kept.lstrip() + trail) if kept.strip() else trail
    return f"{sp.head}{body}</REASONING>{sp.sep}<CONCLUSION>"


def make_probes(response: str, token_ends_fn: Callable[[str], List[int]],
                fractions: Sequence[float] = FRACTIONS) -> Optional[List[Dict]]:
    """One probe per fraction: {frac, prefix, kept_tokens, n_tokens}. None if not probeable."""
    sp = split_response(response)
    if sp is None or not sp.body.strip():
        return None
    ends = token_ends_fn(sp.body)
    out = []
    for f in fractions:
        kept, k = cut_body(sp.body, f, ends)
        out.append({"frac": f, "prefix": build_prefix(sp, kept, full=f >= 1.0),
                    "kept_tokens": k, "n_tokens": len(ends)})
    return out


def forced_text(continuation: str) -> str:
    """Text the scorer reads for a probe: the forced conclusion only."""
    return "<CONCLUSION>" + (continuation or "")


# ── Part A helpers ────────────────────────────────────────────────────────────

def section_chars(text: str) -> Dict[str, int]:
    """Characters per LLaVA-CoT section (0 if missing); 'other' for untagged text."""
    out = {}
    rest = text or ""
    for tag in ("SUMMARY", "CAPTION", "REASONING", "CONCLUSION"):
        m = re.search(rf"<{tag}>(.*?)(?:</{tag}>|$)", rest, re.S)
        out[tag.lower()] = len(m.group(1).strip()) if m else 0
    out["total"] = len((text or "").strip())
    return out


def reasoning_tokens_est(row: Dict) -> Optional[float]:
    """Reasoning length in tokens, estimated as n_new_tokens × reasoning share of characters.
    None for untagged answers."""
    sc = section_chars(row.get("response", ""))
    if not sc["reasoning"] or not sc["total"]:
        return None
    return row.get("n_new_tokens", 0) * sc["reasoning"] / sc["total"]


def loo_difficulty(correct_by_model: Dict[str, Dict[str, int]], model: str, item: str) -> Optional[float]:
    """Share of the OTHER models that got `item` right (None if no other model has it)."""
    others = [c[item] for m, c in correct_by_model.items() if m != model and item in c]
    return sum(others) / len(others) if others else None


def difficulty_bin(p: Optional[float]) -> str:
    """hard: no other model right; easy: all other models right; medium: in between."""
    if p is None:
        return "n/a"
    if p == 0:
        return "hard"
    if p == 1:
        return "easy"
    return "medium"


def shorter_wins(len_a: Dict[str, float], len_b: Dict[str, float],
                 cor_a: Dict[str, int], cor_b: Dict[str, int]) -> Dict[str, int]:
    """Items where exactly one of two models is right: is the right one the shorter?
    Returns counts {shorter_right, longer_right, ties} (ties: equal length, left out of the test)."""
    out = {"shorter_right": 0, "longer_right": 0, "ties": 0}
    for i in set(cor_a) & set(cor_b) & set(len_a) & set(len_b):
        if cor_a[i] == cor_b[i]:
            continue
        la, lb = len_a[i], len_b[i]
        if la == lb:
            out["ties"] += 1
            continue
        right_is_a = cor_a[i] == 1
        right_shorter = (la < lb) if right_is_a else (lb < la)
        out["shorter_right" if right_shorter else "longer_right"] += 1
    return out
