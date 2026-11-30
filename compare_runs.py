#!/usr/bin/env python3
"""
compare_runs.py — Paired comparison of two evaluation runs (e.g. base vs SFT).

Both runs must have been evaluated on the SAME items (same config seed and
eval.*.max_samples), so each question is answered by both models. Items are
matched by id and re-scored with the current common/scoring_logic.py, so a
scorer fix applies to both runs equally.

For each benchmark it reports:
  • accuracy of A and B on the shared items, and the difference B − A
  • 95% paired-bootstrap CI for the difference
  • exact McNemar test (are B's wins/losses vs A more than chance?)
  • answer-extraction failure rate — a sign of format/prompt problems
    rather than reasoning ability
  • per-category breakdown (question type / subject)

Usage:
    python compare_runs.py --a <base_run_dir> --b <sft_run_dir> \\
        [--label-a base] [--label-b sft] [--out comparison.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from common.scoring_logic import (
    _answer_region,
    _extract_boxed,
    _extract_choice_letter,
    _extract_last_number,
    score_mathvision,
    score_mathvista,
    score_mmmu,
)

SCORERS = {
    "mathvista": score_mathvista,
    "mathvision": score_mathvision,
    "mmmu": score_mmmu,
}

# Metadata field used for the per-category breakdown of each benchmark
CATEGORY_KEY = {
    "mathvista": "question_type",
    "mathvision": "subject",
    "mmmu": "subject",
}


# ── Loading ───────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[str(row["id"])] = row
    return rows


def answer_extracted(bench: str, row: dict) -> bool:
    """Did the scorer find any answer at all in the response?"""
    response = row.get("response") or ""
    meta = row.get("metadata") or {}
    gt = str(row.get("gt_answer", "")).strip()
    is_mc = (
        (bench == "mathvista" and meta.get("question_type") == "multi_choice")
        or (bench == "mathvision" and len(gt) == 1 and gt in "ABCDE")
        or (bench == "mmmu" and meta.get("question_type") != "open"
            and len(str(row.get("gt_answer", "")).strip()) == 1)
    )
    if is_mc:
        return _extract_choice_letter(response, meta.get("choices")) is not None
    region = _answer_region(response)
    return bool(_extract_boxed(region) or _extract_last_number(region))


# ── Statistics ────────────────────────────────────────────────────────────────

def mcnemar_exact_p(b_only: int, a_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(a: List[int], b: List[int], iters: int = 10_000,
                        seed: int = 0) -> tuple:
    """95% CI for mean(b) − mean(a), resampling items (pairs kept together)."""
    rng = random.Random(seed)
    n = len(a)
    diffs = [bi - ai for ai, bi in zip(a, b)]
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(iters))
    return stats[int(0.025 * iters)], stats[int(0.975 * iters) - 1]


# ── Comparison ────────────────────────────────────────────────────────────────

def compare_benchmark(bench: str, rows_a: Dict[str, dict], rows_b: Dict[str, dict]) -> Optional[dict]:
    shared = sorted(set(rows_a) & set(rows_b))
    if not shared:
        return None
    scorer = SCORERS[bench]

    # Runs made with older loader code may lack metadata["choices"], which the
    # scorer uses to match answers given as option text. Share it across the
    # pair so both models are scored under identical rules.
    for i in shared:
        ma = rows_a[i].setdefault("metadata", {}) or {}
        mb = rows_b[i].setdefault("metadata", {}) or {}
        rows_a[i]["metadata"], rows_b[i]["metadata"] = ma, mb
        choices = ma.get("choices") or mb.get("choices")
        if choices:
            ma["choices"] = mb["choices"] = choices

    def score(row):
        return int(bool(scorer(row["response"], row["gt_answer"], row.get("metadata") or {})))

    a = [score(rows_a[i]) for i in shared]
    b = [score(rows_b[i]) for i in shared]
    n = len(shared)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    lo, hi = paired_bootstrap_ci(a, b)

    cats = defaultdict(lambda: [0, 0, 0])            # n, correct_a, correct_b
    key = CATEGORY_KEY[bench]
    for i, x, y in zip(shared, a, b):
        c = str((rows_a[i].get("metadata") or {}).get(key) or "unknown")
        cats[c][0] += 1
        cats[c][1] += x
        cats[c][2] += y

    return {
        "n_shared": n,
        "only_in_a": len(set(rows_a) - set(rows_b)),
        "only_in_b": len(set(rows_b) - set(rows_a)),
        "acc_a": sum(a) / n,
        "acc_b": sum(b) / n,
        "delta": (sum(b) - sum(a)) / n,
        "delta_ci95": [lo, hi],
        "b_right_a_wrong": b_only,
        "a_right_b_wrong": a_only,
        "mcnemar_p": mcnemar_exact_p(b_only, a_only),
        "no_answer_rate_a": sum(not answer_extracted(bench, rows_a[i]) for i in shared) / n,
        "no_answer_rate_b": sum(not answer_extracted(bench, rows_b[i]) for i in shared) / n,
        "mean_response_chars_a": sum(len(rows_a[i].get("response") or "") for i in shared) / n,
        "mean_response_chars_b": sum(len(rows_b[i].get("response") or "") for i in shared) / n,
        "by_category": {
            c: {"n": v[0], "acc_a": v[1] / v[0], "acc_b": v[2] / v[0]}
            for c, v in sorted(cats.items(), key=lambda kv: -kv[1][0])
        },
    }


def _caption(text: str) -> str:
    m = re.search(r"<CAPTION>(.*?)(?:</CAPTION>|$)", text or "", re.S)
    return m.group(1) if m else ""


def _jaccard(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa | wb else float("nan")


def caption_similarity(rows_a: Dict[str, dict], rows_b: Dict[str, dict], scorer) -> Optional[dict]:
    """
    Word-overlap (Jaccard) of the <CAPTION> blocks of the two runs, per item.
    Same model, same image → captions near-identical even when the reasoning
    drifts; a different image (e.g. images mis-assigned within a batch) → low
    overlap. Reported separately for items whose correctness flipped.
    """
    shared = [i for i in rows_a if i in rows_b and _caption(rows_a[i]["response"]) and _caption(rows_b[i]["response"])]
    if not shared:
        return None
    sim, flip = {}, {}
    for i in shared:
        sim[i] = _jaccard(_caption(rows_a[i]["response"]), _caption(rows_b[i]["response"]))
        ca = bool(scorer(rows_a[i]["response"], rows_a[i]["gt_answer"], rows_a[i].get("metadata") or {}))
        cb = bool(scorer(rows_b[i]["response"], rows_b[i]["gt_answer"], rows_b[i].get("metadata") or {}))
        flip[i] = "a_only" if ca and not cb else "b_only" if cb and not ca else "same"
    def q(ids):
        v = sorted(sim[i] for i in ids)
        return {"n": len(v), "p10": round(v[int(.1 * (len(v) - 1))], 3), "median": round(v[len(v) // 2], 3),
                "below_0.3": sum(x < 0.3 for x in v)} if v else {"n": 0}
    groups = {g: [i for i in shared if flip[i] == g] for g in ("same", "a_only", "b_only")}
    lowest = sorted(shared, key=lambda i: sim[i])[:5]
    return {"all": q(shared), **{g: q(ids) for g, ids in groups.items()},
            "lowest": [(i, round(sim[i], 3), flip[i]) for i in lowest]}


def main() -> None:
    p = argparse.ArgumentParser(description="Paired comparison of two eval runs")
    p.add_argument("--a", required=True, help="Run dir of model A (e.g. base)")
    p.add_argument("--b", required=True, help="Run dir of model B (e.g. SFT)")
    p.add_argument("--label-a", default="base")
    p.add_argument("--label-b", default="sft")
    p.add_argument("--captions", action="store_true",
                   help="also compare the <CAPTION> blocks (same model in both runs: detects image mix-ups)")
    p.add_argument("--out", default=None,
                   help="Where to write the JSON report (default: <b>/comparison_vs_<label-a>.json)")
    args = p.parse_args()

    dir_a, dir_b = Path(args.a), Path(args.b)
    la, lb = args.label_a, args.label_b
    report = {"a": {"label": la, "run_dir": str(dir_a)},
              "b": {"label": lb, "run_dir": str(dir_b)},
              "benchmarks": {}}

    for bench in SCORERS:
        fa, fb = dir_a / f"eval_{bench}.jsonl", dir_b / f"eval_{bench}.jsonl"
        if not (fa.exists() and fb.exists()):
            print(f"── {bench}: missing {fa if not fa.exists() else fb} — skipped")
            continue
        r = compare_benchmark(bench, load_jsonl(fa), load_jsonl(fb))
        if r is None:
            print(f"── {bench}: no shared item ids — were both runs made with the same seed/max_samples?")
            continue
        report["benchmarks"][bench] = r

        sig = "significant" if r["mcnemar_p"] < 0.05 else "not significant"
        print(f"\n── {bench}  (n={r['n_shared']} shared items)")
        if r["only_in_a"] or r["only_in_b"]:
            print(f"   ⚠ unmatched items: {r['only_in_a']} only in {la}, {r['only_in_b']} only in {lb}")
        print(f"   {la:>6}: {r['acc_a']:.3f}    {lb:>6}: {r['acc_b']:.3f}    "
              f"Δ = {r['delta']:+.3f}  95% CI [{r['delta_ci95'][0]:+.3f}, {r['delta_ci95'][1]:+.3f}]")
        print(f"   {lb} right & {la} wrong: {r['b_right_a_wrong']}   "
              f"{la} right & {lb} wrong: {r['a_right_b_wrong']}   "
              f"McNemar p = {r['mcnemar_p']:.4f} ({sig})")
        print(f"   no answer extracted: {la} {r['no_answer_rate_a']:.1%}   {lb} {r['no_answer_rate_b']:.1%}   "
              f"| mean response chars: {la} {r['mean_response_chars_a']:.0f}   {lb} {r['mean_response_chars_b']:.0f}")
        print(f"   by {CATEGORY_KEY[bench]}:")
        for c, v in list(r["by_category"].items())[:12]:
            print(f"     {c[:34]:<34} n={v['n']:>4}   {la} {v['acc_a']:.2f}   {lb} {v['acc_b']:.2f}   "
                  f"Δ {v['acc_b'] - v['acc_a']:+.2f}")
        if args.captions:
            cs = caption_similarity(load_jsonl(fa), load_jsonl(fb), SCORERS[bench])
            r["caption_similarity"] = cs
            if cs:
                print(f"   CAPTION word overlap (Jaccard) — median / p10 / items below 0.3:")
                for g, lab in (("all", "all"), ("same", "correctness unchanged"),
                               ("a_only", f"{la} right, {lb} wrong"), ("b_only", f"{lb} right, {la} wrong")):
                    v = cs[g]
                    if v.get("n"):
                        print(f"     {lab:<28} n={v['n']:>4}   {v['median']:.2f} / {v['p10']:.2f} / {v['below_0.3']}")
                print(f"     lowest: {cs['lowest']}")

    if not report["benchmarks"]:
        sys.exit("No benchmark could be compared.")
    out = Path(args.out) if args.out else dir_b / f"comparison_vs_{la}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nReport → {out}")


if __name__ == "__main__":
    main()
