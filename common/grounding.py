"""
common/grounding.py — Grounding-consistency metric and reward for E4.4.

A model's <CAPTION> is reduced to a set of geometric *entities*; each one is
checked against the *supported set*: the entities of the question (answer
options removed) ∪ the entities of the item's reference caption (the CAPTION
of the GPT-4o LLaVA-CoT trace). No image is read: the reference caption is a
pseudo-ground truth (docs/E4_4_PLAN.md).

Entity kinds (string keys, so they can be logged and compared):
    pt:A        a point label (from segments, angles, polygons, "point A", "centre O")
    seg:AB      a segment / line / chord, unordered (AB = BA)
    ang:B:AC    a three-letter angle, vertex B, ends sorted (∠ABC = ∠CBA)
    ang:B       a one-letter angle ∠B;  ang:#1  a numbered angle ∠1
    poly:ABC    a polygon (triangle, quadrilateral, …) by its vertex set
    circ:O      a circle named by its centre (⊙O, circle O, centre O)
    val:2.4     a numeric value, units and degree signs dropped (50° = 50 degrees = 50)
    kw:parallel a relation / shape word (parallel, perpendicular, diameter, tangent, …)

Support is checked against a *closure* of the supported set, so a caption is
not penalised for naming what the question implies:
    • the sides of a stated polygon (triangle ABC supports AB, BC, CA; ABCD supports AB … DA),
    • the two arms of a stated angle (∠ABC supports BA, BC),
    • a three-letter angle and a one-letter angle with the same vertex match each other
      (∠ACB ↔ ∠C), as do circle names and their centre point,
    • "right angle / right triangle / right-angled" and 90 support each other.

Scores (per caption):
    precision = |asserted ∩ closure(supported)| / |asserted|
    recall    = |reference ∩ closure(asserted)| / |reference|   (reference caption entities;
                the question's if there is no reference caption)
    F0.5      = 1.25·P·R / (0.25·P + R)    (precision weighted ×2 over recall)
No <CAPTION> block, or a caption with no entities → reward 0 and precision None.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set

# ── Caption block ─────────────────────────────────────────────────────────────

_CAPTION = re.compile(r"<CAPTION>(.*?)(?:</CAPTION>|<REASONING>|<CONCLUSION>|$)", re.S)


def extract_caption(text: str) -> Optional[str]:
    """Content of the FIRST <CAPTION> block (cut at the next tag if unterminated); None if absent."""
    m = _CAPTION.search(text or "")
    return m.group(1).strip() if m else None


# ── Question cleaning ─────────────────────────────────────────────────────────

_CHOICE_LINE = re.compile(r"^\s*\(?[A-E]\s*[\.\):：）]\s*.*$")
_INLINE_CHOICES = re.compile(r"(?:Choices?|Options?)\s*:.*$", re.S | re.I)
_HINT = re.compile(r"^\s*Hint:.*$", re.I)


def question_stem(question: str) -> str:
    """The question without its answer options (option values must not count as support)."""
    lines = [l for l in (question or "").splitlines()
             if not _CHOICE_LINE.match(l) and not _HINT.match(l)]
    return _INLINE_CHOICES.sub("", "\n".join(lines))


# ── Text normalisation ────────────────────────────────────────────────────────

_PRIME = "′"


def _clean(text: str) -> str:
    """LaTeX and symbol variants → one plain form the extractor can read."""
    s = text or ""
    for a, b in (("\\(", " "), ("\\)", " "), ("\\[", " "), ("\\]", " "), ("$", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"√\1", s)
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "°", s)
    s = re.sub(r"\\(?:overline|text|mathrm|mathit|widehat|hat|overarc|stackrel)\s*\{([^{}]*)\}", r"\1", s)
    for a, b in (("\\triangle", "△"), ("\\angle", "∠"), ("\\odot", "⊙"), ("\\circ", "°"),
                 ("\\parallel", "∥"), ("\\perp", "⊥"), ("\\cong", "≅"), ("\\sim", "∽"),
                 ("\\prime", _PRIME), ("\\cdot", "·"), ("\\times", "×"), ("\\pi", "π")):
        s = s.replace(a, b)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)          # any other command
    s = s.replace("{", " ").replace("}", " ")
    s = s.replace("’", _PRIME).replace("'", _PRIME).replace("‘", _PRIME)
    s = s.replace("∠ ", "∠").replace("△ ", "△").replace("⊙ ", "⊙")
    s = s.replace("//", "∥").replace("º", "°").replace("˚", "°")
    return s


# ── Entity extraction ─────────────────────────────────────────────────────────

_LBL = rf"[A-Z]{_PRIME}?"
# A run of ≥ 2 point labels, not glued to other letters ("AB", "ABCD", "B′C′"); excludes
# capitalised words because a label run must be followed by a non-letter.
_LABEL_RUN = re.compile(rf"(?<![A-Za-z\\])((?:{_LBL}){{2,}})(?![A-Za-z])")
_ANGLE = re.compile(rf"(?:∠|\b(?i:angles?)\s+)((?:{_LBL}){{1,3}}|\d+)(?![A-Za-z0-9])")
_ANGLE_LIST_TAIL = re.compile(rf"\s*(?:,|and|,\s*and)\s*(?:∠)?((?:{_LBL}){{1,3}}|\d+)(?![A-Za-z0-9])")
_TRIANGLE = re.compile(rf"(?:△|\b(?i:triangles?)\s+)((?:{_LBL}){{3}})(?![A-Za-z])")
_CIRCLE = re.compile(rf"(?:⊙|\b(?i:(?:circle|semicircle)\s+|cent(?:er|re)(?:\s+(?:at|of the circle(?:\s+at)?|is))?\s+(?:point\s+)?))({_LBL})(?![A-Za-z])")
_POINTS = re.compile(rf"\b(?i:points?|vertex|vertices|foot(?:\s+of\s+the\s+perpendicular)?|at|intersect(?:s|ing)?\s+(?:\w+\s+)?at)\s+((?:{_LBL})(?:\s*(?:,|and|,\s*and)\s*{_LBL})*)(?![A-Za-z])")
_NUMBER = re.compile(r"(?<![A-Za-z0-9.∠])(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)(?![0-9])")

_KEYWORDS: Dict[str, str] = {
    # relations
    r"∥|\bparallel\b": "parallel",
    r"⊥|\bperpendicular": "perpendicular",
    r"\bright[\s-]+(?:angle|triangle)|\bright-angled\b": "right",
    r"\bdiameters?\b": "diameter",
    r"\bradius\b|\bradii\b": "radius",
    r"\bchords?\b": "chord",
    r"\btangen(?:t|cy|ts)\b": "tangent",
    r"\bmid-?points?\b": "midpoint",
    r"\bbisect(?:s|or|ors|ing)?\b": "bisector",
    r"\binscribed\b|\bincircle\b|\bincent(?:er|re)\b": "inscribed",
    r"\bcircumscribed\b|\bcircumcircle\b|\bcircumcent(?:er|re)\b": "circumscribed",
    r"\bcongruent\b|≅": "congruent",
    r"\bsimilar\s+(?:triangles?|to)\b|∽": "similar",
    r"\barcs?\b": "arc",
    r"\bfold(?:s|ed|ing)?\b": "fold",
    r"\brotat(?:e|es|ed|ing|ion)\b": "rotation",
    r"\btranslat(?:e|es|ed|ing|ion)\b": "translation",
    r"\bsymmetric(?:al)?\b|\breflect(?:ion|ed)\b": "symmetry",
    # shapes
    r"⊙|\bcircles?\b": "circle",
    r"\bsemicircles?\b|\bsemi-circles?\b": "semicircle",
    r"\bisosceles\b": "isosceles",
    r"\bequilateral\b": "equilateral",
    r"\bparallelograms?\b|▱": "parallelogram",
    r"\brhomb(?:us|i|uses)\b": "rhombus",
    r"\brectang(?:le|les|ular)\b": "rectangle",
    r"\bsquares?\b": "square",
    r"\btrapez(?:oid|ium|oids|iums)\b": "trapezoid",
    r"\bpentagons?\b": "pentagon",
    r"\bhexagons?\b": "hexagon",
    r"\bcones?\b|\bcylinders?\b|\bsectors?\b": "solid_or_sector",
}
_KEYWORD_RES = [(re.compile(p, re.I), k) for p, k in _KEYWORDS.items()]


def _labels(run: str) -> List[str]:
    return re.findall(_LBL, run)


def _seg(a: str, b: str) -> str:
    return "seg:" + "".join(sorted((a, b)))


def _ang(lbls: Sequence[str]) -> str:
    if len(lbls) == 1:
        return "ang:" + lbls[0]
    if len(lbls) == 3:
        a, v, b = lbls
        return f"ang:{v}:" + "".join(sorted((a, b)))
    return "ang:" + "".join(lbls)       # two letters after ∠ is malformed; keep it literal


def _num(s: str) -> str:
    if "/" in s:
        n, d = s.split("/")
        try:
            return _num(repr(round(float(n) / float(d), 4)))
        except ZeroDivisionError:
            return s
    x = float(s)
    return str(int(x)) if x == int(x) else repr(round(x, 4))


def extract_entities(text: str) -> Set[str]:
    """Geometric entities asserted in a text (see module docstring for the kinds)."""
    s = _clean(text)
    ents: Set[str] = set()
    consumed: List[tuple] = []          # spans already read as angles / triangles / circles

    def take(m: re.Match, grp: int = 1) -> None:
        consumed.append(m.span(grp))

    # angles (incl. "angles ABC and DEF")
    for m in _ANGLE.finditer(s):
        tok = m.group(1)
        if tok.isdigit():
            ents.add("ang:#" + tok)
        else:
            lb = _labels(tok)
            ents.add(_ang(lb))
            ents.update("pt:" + x for x in lb)
        take(m)
        tail_pos = m.end()
        if m.group(0)[:1].lower() == "a":            # list after the word "angles"
            while True:
                t = _ANGLE_LIST_TAIL.match(s, tail_pos)
                if not t:
                    break
                tok = t.group(1)
                if tok.isdigit():
                    ents.add("ang:#" + tok)
                else:
                    lb = _labels(tok)
                    ents.add(_ang(lb))
                    ents.update("pt:" + x for x in lb)
                consumed.append(t.span(1))
                tail_pos = t.end()

    for m in _TRIANGLE.finditer(s):
        lb = _labels(m.group(1))
        ents.add("poly:" + "".join(sorted(lb)))
        ents.update("pt:" + x for x in lb)
        take(m)

    for m in _CIRCLE.finditer(s):
        ents.add("circ:" + m.group(1))
        ents.add("pt:" + m.group(1))
        take(m)

    def is_consumed(span: tuple) -> bool:
        return any(a <= span[0] and span[1] <= b for a, b in consumed)

    for m in _LABEL_RUN.finditer(s):
        if is_consumed(m.span(1)):
            continue
        lb = _labels(m.group(1))
        ents.update("pt:" + x for x in lb)
        if len(lb) == 2:
            ents.add(_seg(*lb))
        else:
            ents.add("poly:" + "".join(sorted(lb)))

    for m in _POINTS.finditer(s):
        for x in _labels(m.group(1)):
            ents.add("pt:" + x)

    for m in _NUMBER.finditer(s):
        start = m.start(1)
        if (start > 0 and s[start - 1] == "∠") or is_consumed(m.span(1)):
            continue
        ents.add("val:" + _num(m.group(1)))

    for rx, k in _KEYWORD_RES:
        if rx.search(s):
            ents.add("kw:" + k)
    if "kw:right" in ents:
        ents.add("val:90")
    if "kw:semicircle" in ents:
        ents.add("kw:circle")
    return ents


# ── Support closure and matching ──────────────────────────────────────────────

def _polygon_sides(verts: str) -> List[str]:
    """Sides of a triangle given by its (sorted) vertex set. Larger polygons get their
    sides from the written label order instead (`ordered_polys` in `closure`)."""
    lb = _labels(verts)
    if len(lb) == 3:
        return [_seg(lb[0], lb[1]), _seg(lb[1], lb[2]), _seg(lb[0], lb[2])]
    return []


def closure(ents: Iterable[str], ordered_polys: Iterable[str] = ()) -> Set[str]:
    """Entities implied by `ents` (see module docstring). `ordered_polys` are polygon label
    runs in written order ("ABCD"), whose cyclic sides are added."""
    out = set(ents)
    for e in list(out):
        if e.startswith("poly:"):
            out.update(_polygon_sides(e[5:]))
        elif e.startswith("ang:") and e.count(":") == 2:
            _, v, ends = e.split(":")
            for x in _labels(ends):
                out.add(_seg(v, x))
            out.add("ang:" + v)                      # ∠ACB ↔ ∠C
        elif e.startswith("circ:"):
            out.add("pt:" + e[5:])
        elif e == "val:90":
            out.add("kw:right")
        elif e == "kw:perpendicular":           # ⊥ means a right angle
            out.update(("kw:right", "val:90"))
    for run in ordered_polys:
        lb = _labels(run)
        if len(lb) >= 4:
            out.update(_seg(lb[i], lb[(i + 1) % len(lb)]) for i in range(len(lb)))
    return out


def _ordered_polys(text: str) -> List[str]:
    return [m.group(1) for m in _LABEL_RUN.finditer(_clean(text)) if len(_labels(m.group(1))) >= 4]


def _matches(e: str, support: Set[str]) -> bool:
    if e in support:
        return True
    # same vertex, one- vs three-letter naming: ∠C ↔ ∠ACB (in either direction)
    if e.startswith("ang:") and not e.startswith("ang:#"):
        if e.count(":") == 1:
            v = e[4:]
            return any(s.startswith(f"ang:{v}:") for s in support)
        return "ang:" + e.split(":")[1] in support
    return False


# ── Scores ────────────────────────────────────────────────────────────────────

@dataclass
class GroundingScore:
    precision: Optional[float]          # None when the caption is missing or has no entities
    recall: Optional[float]             # None when the supported set is empty
    f05: float                          # the reward value (0 when precision is None)
    n_asserted: int
    n_supported: int                    # size of the recall target (reference caption entities)
    unsupported: List[str] = field(default_factory=list)
    missed: List[str] = field(default_factory=list)
    has_caption: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {"precision": self.precision, "recall": self.recall, "f05": self.f05,
                "n_asserted": self.n_asserted, "n_supported": self.n_supported,
                "unsupported": self.unsupported, "missed": self.missed,
                "has_caption": self.has_caption}


def f_beta(p: float, r: float, beta: float = 0.5) -> float:
    b2 = beta * beta
    return 0.0 if p + r == 0 else (1 + b2) * p * r / (b2 * p + r)


def supported_set(question: str, reference_caption: Optional[str]) -> Set[str]:
    return extract_entities(question_stem(question)) | extract_entities(reference_caption or "")


def score_caption(caption: Optional[str], question: str, reference_caption: Optional[str]) -> GroundingScore:
    """Grounding score of one caption.
    Precision: asserted entities checked against question ∪ reference caption (closed).
    Recall: coverage of the reference caption's entities (of the question's when there is
    no reference), so a caption is not asked to state the question's unknown."""
    q_ents = extract_entities(question_stem(question))
    ref_ents = extract_entities(reference_caption or "")
    sup = q_ents | ref_ents
    target = ref_ents or q_ents
    if caption is None:
        return GroundingScore(None, None, 0.0, 0, len(target), has_caption=False)
    asserted = extract_entities(caption)
    if not asserted:
        return GroundingScore(None, 0.0 if target else None, 0.0, 0, len(target))
    sup_closed = closure(sup, _ordered_polys(question_stem(question)) + _ordered_polys(reference_caption or ""))
    unsupported = sorted(e for e in asserted if not _matches(e, sup_closed))
    p = 1 - len(unsupported) / len(asserted)
    if not target:
        return GroundingScore(p, None, p, len(asserted), 0, unsupported)
    asr_closed = closure(asserted, _ordered_polys(caption))
    missed = sorted(e for e in target if not _matches(e, asr_closed))
    r = 1 - len(missed) / len(target)
    return GroundingScore(p, r, f_beta(p, r), len(asserted), len(target), unsupported, missed)


def score_response(response: str, question: str, reference: str) -> GroundingScore:
    """Score a full model response against the full reference trace (CAPTIONs taken from both)."""
    return score_caption(extract_caption(response), question, extract_caption(reference))


# ── TRL reward ────────────────────────────────────────────────────────────────

def grounding_reward(completions: List[Any], question: List[str], ref_caption: List[str],
                     **kwargs) -> List[float]:
    """F0.5 grounding score of each completion's CAPTION (0 without a CAPTION).
    Dataset columns `question` (raw question text) and `ref_caption` arrive aligned."""
    from common.rewards import _completion_text
    return [score_caption(extract_caption(_completion_text(c)), q, rc).f05
            for c, q, rc in zip(completions, question, ref_caption)]
