#!/usr/bin/env python3
"""
E4_2_report.py — Task 7 of E4.2: statistics, figures and the pre-registered verdict.

Reads only the evaluation JSONLs (E4_2_eval.py) and the GRPO training log, so
one command rebuilds the whole report. Items are joined by id; the report
stops if the two models were not evaluated on the same items.

Decision rule (docs/E4_2_PLAN.md, fixed before any GRPO result):
  primary = GeoQA+ held-out test, Δ = acc(GRPO) − acc(SFT), 95% CI from a
  bootstrap over DIAGRAMS (400 items sit on 225 diagrams), exact McNemar p.
    RL helps (pilot)                 Δ ≥ +3 pts, CI lower > 0, p < 0.05
    No measurable effect             CI contains 0
    RL hurts                         CI upper < 0
    Helps in-domain, costs transfer  primary helps AND MathVista or MMMU has CI upper < 0
  A guardrail whose CI contains 0 is reported as "no detectable transfer cost;
  drops larger than |CI lower| are ruled out". MathVision is secondary (trend only).

Outputs (<output_root>/e4_2/report/):
  verdict.md, results_table.md/.csv, fig_delta_forest.png, fig_training_curves.png,
  fig_learning_curve.png, fig_length.png, flips.md, summary.json

Usage:
    python E4_2_report.py
    python E4_2_report.py --grpo-tag grpo_s42 --ckpts grpo_s42_ckpt50:50,grpo_s42_ckpt100:100
    (put --set last)
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from common.config import base_argparser, load_config
from common.rewards import extract_conclusion, is_correct_lenient, predicted_letter_lenient
from common.stats import detectable_effect, discordant, mcnemar_exact, paired_bootstrap, wilson_ci

BENCHES = ["geoqa_test", "mathvista", "mmmu", "mathvision"]
NAMES = {"geoqa_test": "GeoQA+ test (primary)", "mathvista": "MathVista testmini",
         "mmmu": "MMMU validation", "mathvision": "MathVision test"}
ROLES = {"geoqa_test": "primary", "mathvista": "guardrail", "mmmu": "guardrail", "mathvision": "secondary"}
HELP_MIN_DELTA = 0.03


# ── Loading ───────────────────────────────────────────────────────────────────

def load_rows(path: Path) -> Dict[str, dict]:
    if not path.is_file():
        return {}
    with open(path) as fh:
        return {str(r["id"]): r for r in map(json.loads, (l for l in fh if l.strip()))}


def score_rows(bench: str, rows: Dict[str, dict]) -> Dict[str, int]:
    from E4_2_eval import SCORERS
    return {i: int(bool(SCORERS[bench](r))) for i, r in rows.items()}


def pct(x: float) -> str:
    return f"{100 * x:+.1f}" if x == x else "n/a"


# ── Per-benchmark comparison ──────────────────────────────────────────────────

def compare(bench: str, sft: Dict[str, dict], grpo: Dict[str, dict], n_boot: int) -> dict:
    if set(sft) != set(grpo):
        sys.exit(f"✗  {bench}: item ids differ between models "
                 f"({len(set(sft) - set(grpo))} only in SFT, {len(set(grpo) - set(sft))} only in GRPO) — "
                 "evaluate both with the same harness and settings")
    ids = sorted(sft)
    sa, sb = score_rows(bench, sft), score_rows(bench, grpo)
    a, b = [sa[i] for i in ids], [sb[i] for i in ids]
    n = len(ids)
    b_cnt, c_cnt = discordant(a, b)
    item = paired_bootstrap(a, b, n=n_boot, seed=0)
    res = {
        "bench": bench, "role": ROLES[bench], "n": n,
        "acc_sft": sum(a) / n, "acc_grpo": sum(b) / n,
        "ci_sft": wilson_ci(sum(a), n), "ci_grpo": wilson_ci(sum(b), n),
        "delta": item["delta"], "boot_item": item,
        "right_to_wrong": b_cnt, "wrong_to_right": c_cnt,
        "mcnemar_p": mcnemar_exact(b_cnt, c_cnt),
        "batch_size_mismatch": sum(1 for i in ids if sft[i].get("batch_size") != grpo[i].get("batch_size")),
        "ids": ids, "a": a, "b": b,
    }
    if bench == "geoqa_test":
        clusters = [(sft[i].get("metadata") or {}).get("image", i) for i in ids]
        res["boot_cluster"] = paired_bootstrap(a, b, n=n_boot, seed=0, clusters=clusters)
    res["ci"] = res.get("boot_cluster", item)
    res["detectable_effect"] = detectable_effect(res["ci"]["se"])
    return res


def process_metrics(rows: Dict[str, dict], correct: Dict[str, int]) -> dict:
    ids = sorted(rows)
    lens = [rows[i].get("n_new_tokens", 0) for i in ids]
    n = len(ids)
    out = {"mean_tokens": sum(lens) / n, "hit_limit": sum(bool(rows[i].get("hit_limit")) for i in ids) / n,
           "tags_ok": sum(bool(rows[i].get("tags_ok")) for i in ids) / n}
    s = sorted(lens)
    cuts = [s[int(q * (n - 1))] for q in (0.25, 0.5, 0.75)]
    qa = [[0, 0] for _ in range(4)]
    for i, L in zip(ids, lens):
        q = sum(L > c for c in cuts)
        qa[q][0] += 1
        qa[q][1] += correct[i]
    out["acc_by_length_quartile"] = [x[1] / x[0] if x[0] else None for x in qa]
    out["length_quartile_cuts"] = cuts
    return out


# ── Format vs reasoning: answer-extraction split ──────────────────────────────

def extraction_split(bench: str, r: dict, sft: Dict[str, dict], grpo: Dict[str, dict], n_boot: int) -> dict:
    """
    How much of Δ is answer readability rather than reasoning?
    An unreadable answer (scorer finds no answer) counts as wrong, so a model
    can gain just by stating answers readably. Extraction-driven flips are
      fixed via extraction : SFT wrong because its answer was unreadable, GRPO right
      broken via extraction: SFT right, GRPO wrong because its answer was unreadable
    The readable-only Δ treats those flips as unchanged (GRPO's score set to SFT's
    on those items); GeoQA+ resamples diagrams for its CI, like the primary endpoint.
    Descriptive: the pre-registered verdict always uses the full Δ.
    """
    from E4_2_eval import _answer_found
    ids, a, b = r["ids"], r["a"], r["b"]
    fs = [_answer_found(bench, sft[i]) for i in ids]
    fg = [_answer_found(bench, grpo[i]) for i in ids]
    fixed_ex = [y and not x and not f for x, y, f in zip(a, b, fs)]
    broken_ex = [x and not y and not g for x, y, g in zip(a, b, fg)]
    b_read = [x if (fe or be) else y for x, y, fe, be in zip(a, b, fixed_ex, broken_ex)]
    clusters = [(sft[i].get("metadata") or {}).get("image", i) for i in ids] if bench == "geoqa_test" else None
    bt = paired_bootstrap(a, b_read, n=n_boot, seed=0, clusters=clusters)
    rw, wr = discordant(a, b_read)
    n = len(ids)
    return {"no_answer_sft": sum(not f for f in fs) / n, "no_answer_grpo": sum(not g for g in fg) / n,
            "fixed_via_extraction": sum(fixed_ex), "broken_via_extraction": sum(broken_ex),
            "extraction_net_items": sum(fixed_ex) - sum(broken_ex),
            "readable_right_to_wrong": rw, "readable_wrong_to_right": wr,
            "readable_delta": bt["delta"], "readable_ci_lo": bt["ci_lo"], "readable_ci_hi": bt["ci_hi"],
            "readable_mcnemar_p": mcnemar_exact(rw, wr),
            "ci_method": "diagrams" if clusters else "items"}


def write_extraction_split(out: Path, res: Dict[str, dict]) -> None:
    lines = ["# Format vs reasoning: how much of Δ is answer readability? (descriptive)\n",
             "\nAn answer the scorer cannot read counts as wrong. *Fixed via extraction* = wrong→right items "
             "where SFT's answer was unreadable; *broken via extraction* = right→wrong items where GRPO's was. "
             "*Readable-only Δ* counts those flips as unchanged, i.e. the change on answers both models "
             "stated readably. The pre-registered verdict uses the full Δ.\n\n",
             "| benchmark | n | no answer SFT | no answer GRPO | Δ full (pts) | fixed via extraction | "
             "broken via extraction | readable wrong→right | readable right→wrong | readable-only Δ (pts) | "
             "95% CI | CI over | McNemar p |\n",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|\n"]
    for b in BENCHES:
        if b not in res or "extraction" not in res[b]:
            continue
        r, x = res[b], res[b]["extraction"]
        lines.append(f"| {NAMES[b]} | {r['n']} | {100 * x['no_answer_sft']:.1f}% | {100 * x['no_answer_grpo']:.1f}% | "
                     f"{pct(r['delta'])} | {x['fixed_via_extraction']} | {x['broken_via_extraction']} | "
                     f"{x['readable_wrong_to_right']} | {x['readable_right_to_wrong']} | {pct(x['readable_delta'])} | "
                     f"[{pct(x['readable_ci_lo'])}, {pct(x['readable_ci_hi'])}] | {x['ci_method']} | "
                     f"{x['readable_mcnemar_p']:.3f} |\n")
    (out / "extraction_split.md").write_text("".join(lines))


# ── Instruct → SFT → GRPO (context, not pre-registered) ───────────────────────

def instruct_comparison(rows_by_bench: Dict[str, tuple], instruct_dir: Path, n_boot: int) -> Dict[str, dict]:
    """
    Instruct model (no adapter) vs SFT and vs GRPO, all three evaluated with the
    same E4.2 harness (items, prompt, batches). GeoQA+ uses the LENIENT scorer
    for all three models — the Instruct model writes no CONCLUSION block, so
    the strict rule would score it ≈ 0 for format, not geometry. The other
    benchmarks use their standard scorers. Paired Δ with bootstrap CIs (GeoQA+
    over diagrams) and exact McNemar p; descriptive context for the verdict.
    """
    from E4_2_eval import SCORERS, _answer_found
    out = {}
    for b in BENCHES:
        if b not in rows_by_bench:
            continue
        inst = load_rows(instruct_dir / f"eval_{b}.jsonl")
        if not inst:
            continue
        sft, grpo = rows_by_bench[b]
        if set(inst) != set(sft):
            print(f"[report] ⚠ instruct {b}: item ids differ from SFT — left out of the Instruct comparison")
            continue
        ids = sorted(sft)
        if b == "geoqa_test":
            score = lambda r: int(is_correct_lenient(r["response"], r["gt_answer"], r["metadata"]["choices"]))
            found = lambda r: predicted_letter_lenient(r["response"], r["metadata"]["choices"]) is not None
            clusters = [(sft[i].get("metadata") or {}).get("image", i) for i in ids]
        else:
            score = lambda r, b=b: int(bool(SCORERS[b](r)))
            found = lambda r, b=b: _answer_found(b, r)
            clusters = None
        ci_ = [score(inst[i]) for i in ids]
        row = {"n": len(ids), "scorer": "lenient" if b == "geoqa_test" else "standard",
               "acc_instruct": sum(ci_) / len(ids), "ci_instruct": wilson_ci(sum(ci_), len(ids)),
               "no_answer_instruct": sum(not found(inst[i]) for i in ids) / len(ids),
               "mean_tokens_instruct": sum(inst[i].get("n_new_tokens", 0) for i in ids) / len(ids),
               "batch_size_mismatch": sum(1 for i in ids if inst[i].get("batch_size") != sft[i].get("batch_size"))}
        for name, rows in (("sft", sft), ("grpo", grpo)):
            c = [score(rows[i]) for i in ids]
            bt = paired_bootstrap(ci_, c, n=n_boot, seed=0, clusters=clusters)
            rw, wr = discordant(ci_, c)
            row.update({f"acc_{name}": sum(c) / len(ids), f"ci_{name}": wilson_ci(sum(c), len(ids)),
                        f"no_answer_{name}": sum(not found(rows[i]) for i in ids) / len(ids),
                        f"delta_{name}": bt["delta"], f"delta_{name}_ci": [bt["ci_lo"], bt["ci_hi"]],
                        f"right_to_wrong_{name}": rw, f"wrong_to_right_{name}": wr,
                        f"mcnemar_p_{name}": mcnemar_exact(rw, wr)})
        out[b] = row
    return out


def write_instruct_comparison(out: Path, comp: Dict[str, dict], res: Dict[str, dict]) -> None:
    lines = ["# Instruct → SFT → GRPO (context, not pre-registered)\n",
             "\nAll three models evaluated with the same E4.2 harness: same items, prompt, batched greedy "
             "decoding and batch composition. **GeoQA+ uses the lenient scorer for all three models** "
             "(free-text answers allowed), because the Instruct model writes no CONCLUSION block; the "
             "pre-registered SFT vs GRPO result (strict scorer) is in verdict.md. Δ are paired with "
             "bootstrap 95% CIs (GeoQA+ over diagrams) and exact McNemar p.\n\n",
             "| benchmark | n | scorer | Instruct | SFT | SFT + GRPO | Δ SFT − Instruct [95% CI] | p | "
             "Δ GRPO − Instruct [95% CI] | p |\n",
             "|---|---:|---|---:|---:|---:|---|---:|---|---:|\n"]
    for b in BENCHES:
        if b not in comp:
            continue
        x = comp[b]
        lines.append(f"| {NAMES[b]} | {x['n']} | {x['scorer']} | {100 * x['acc_instruct']:.1f} | "
                     f"{100 * x['acc_sft']:.1f} | {100 * x['acc_grpo']:.1f} | "
                     f"{pct(x['delta_sft'])} [{pct(x['delta_sft_ci'][0])}, {pct(x['delta_sft_ci'][1])}] | "
                     f"{x['mcnemar_p_sft']:.3f} | "
                     f"{pct(x['delta_grpo'])} [{pct(x['delta_grpo_ci'][0])}, {pct(x['delta_grpo_ci'][1])}] | "
                     f"{x['mcnemar_p_grpo']:.3f} |\n")
    lines += ["\n## Answers the scorer could not read\n\n",
              "| benchmark | Instruct | SFT | SFT + GRPO | mean tokens Instruct |\n|---|---:|---:|---:|---:|\n"]
    for b in BENCHES:
        if b in comp:
            x = comp[b]
            lines.append(f"| {NAMES[b]} | {100 * x['no_answer_instruct']:.1f}% | {100 * x['no_answer_sft']:.1f}% | "
                         f"{100 * x['no_answer_grpo']:.1f}% | {x['mean_tokens_instruct']:.0f} |\n")
    if "geoqa_test" in comp and "geoqa_test" in res:
        r = res["geoqa_test"]
        lines.append(f"\nFor reference, GeoQA+ with the strict (pre-registered) scorer: SFT {100 * r['acc_sft']:.1f}%, "
                     f"GRPO {100 * r['acc_grpo']:.1f}%; the Instruct model cannot be scored strictly.\n")
    mism = {b: x["batch_size_mismatch"] for b, x in comp.items() if x["batch_size_mismatch"]}
    if mism:
        lines.append(f"\n⚠ Items run with a different batch size for Instruct than for SFT: {mism}.\n")
    (out / "instruct_comparison.md").write_text("".join(lines))


# ── MathVista subsets (exploratory) ───────────────────────────────────────────

def mathvista_subsets(r: dict, rows: Dict[str, dict], n_boot: int,
                      grpo_rows: Optional[Dict[str, dict]] = None) -> List[dict]:
    """
    Paired SFT→GRPO comparison on MathVista subsets defined by MathVista's own
    metadata: items sourced from GeoQA+ (the RL training domain, also part of
    LLaVA-CoT), the rest, and each task. Exploratory, decided after the main
    result: CIs are descriptive (no multiplicity correction), subsets are small.

    With grpo_rows, each subset also gets, per model, the share of answers the
    scorer could not read and the mean answer length, plus how many flips are
    explained by answer extraction alone: wrong→right items where SFT's answer
    was unreadable, right→wrong items where GRPO's was. A gain made mostly of
    the former is easier scoring, not better reasoning.
    """
    from E4_2_eval import _answer_found
    meta = {i: rows[i].get("metadata") or {} for i in r["ids"]}
    found_s = {i: _answer_found("mathvista", rows[i]) for i in r["ids"]}
    found_g = {i: _answer_found("mathvista", grpo_rows[i]) for i in r["ids"]} if grpo_rows else None
    is_geoqa = lambda i: "geoqa" in str(meta[i].get("source", "")).lower()
    groups = [("GeoQA+-sourced", is_geoqa), ("not GeoQA+-sourced", lambda i: not is_geoqa(i))]
    for t in sorted({str(m.get("task") or "unknown") for m in meta.values()}):
        groups.append((f"task: {t}", lambda i, t=t: str(meta[i].get("task") or "unknown") == t))
    out = []
    for name, keep in groups:
        idx = [k for k, i in enumerate(r["ids"]) if keep(i)]
        if not idx:
            continue
        a, b = [r["a"][k] for k in idx], [r["b"][k] for k in idx]
        bt = paired_bootstrap(a, b, n=n_boot, seed=0)
        rw, wr = discordant(a, b)
        row = {"subset": name, "n": len(idx), "acc_sft": sum(a) / len(a), "acc_grpo": sum(b) / len(b),
               "delta": bt["delta"], "ci_lo": bt["ci_lo"], "ci_hi": bt["ci_hi"],
               "right_to_wrong": rw, "wrong_to_right": wr, "mcnemar_p": mcnemar_exact(rw, wr),
               "net_items": wr - rw}
        if found_g is not None:
            ids = [r["ids"][k] for k in idx]
            row.update({
                "no_answer_sft": sum(not found_s[i] for i in ids) / len(ids),
                "no_answer_grpo": sum(not found_g[i] for i in ids) / len(ids),
                "mean_tokens_sft": sum(rows[i].get("n_new_tokens", 0) for i in ids) / len(ids),
                "mean_tokens_grpo": sum(grpo_rows[i].get("n_new_tokens", 0) for i in ids) / len(ids),
                "fixed_via_extraction": sum(1 for k, i in zip(idx, ids)
                                            if r["b"][k] and not r["a"][k] and not found_s[i]),
                "broken_via_extraction": sum(1 for k, i in zip(idx, ids)
                                             if r["a"][k] and not r["b"][k] and not found_g[i]),
            })
        out.append(row)
    return out


def write_mathvista_subsets(out: Path, subsets: List[dict], total_net: int) -> None:
    lines = ["# MathVista testmini: where does the SFT → GRPO change come from? (exploratory)\n",
             "\nSubsets from MathVista's own metadata (`source`, `task`). Decided after the main result; "
             "CIs are item-bootstrap and descriptive (no multiplicity correction). "
             f"Net change over all 1000 items: {total_net:+d} items.\n\n",
             "| subset | n | SFT | GRPO | Δ (pts) | 95% CI | right→wrong | wrong→right | net items | McNemar p |\n",
             "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|\n"]
    for x in subsets:
        lines.append(f"| {x['subset']} | {x['n']} | {100 * x['acc_sft']:.1f} | {100 * x['acc_grpo']:.1f} | "
                     f"{pct(x['delta'])} | [{pct(x['ci_lo'])}, {pct(x['ci_hi'])}] | {x['right_to_wrong']} | "
                     f"{x['wrong_to_right']} | {x['net_items']:+d} | {x['mcnemar_p']:.3f} |\n")
    if subsets and "no_answer_sft" in subsets[0]:
        lines += ["\n## Answer extraction and length\n",
                  "\n*No answer* = the scorer could not read any answer from the response (counted as wrong). "
                  "*Fixed via extraction* = wrong→right items where SFT's answer was unreadable; *broken via "
                  "extraction* = right→wrong items where GRPO's was. If most of a subset's wrong→right flips are "
                  "fixed via extraction, its gain reflects easier scoring rather than better reasoning.\n\n",
                  "| subset | n | no answer SFT | no answer GRPO | mean tokens SFT | mean tokens GRPO | "
                  "wrong→right | fixed via extraction | right→wrong | broken via extraction |\n",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"]
        for x in subsets:
            lines.append(f"| {x['subset']} | {x['n']} | {100 * x['no_answer_sft']:.1f}% | "
                         f"{100 * x['no_answer_grpo']:.1f}% | {x['mean_tokens_sft']:.0f} | "
                         f"{x['mean_tokens_grpo']:.0f} | {x['wrong_to_right']} | {x['fixed_via_extraction']} | "
                         f"{x['right_to_wrong']} | {x['broken_via_extraction']} |\n")
    (out / "mathvista_subsets.md").write_text("".join(lines))


# ── Verdict ───────────────────────────────────────────────────────────────────

def verdict(res: Dict[str, dict]) -> dict:
    p = res["geoqa_test"]
    lo, hi, d = p["ci"]["ci_lo"], p["ci"]["ci_hi"], p["delta"]
    helps = d >= HELP_MIN_DELTA and lo > 0 and p["mcnemar_p"] < 0.05
    if helps:
        primary = "RL helps (pilot)"
    elif hi < 0:
        primary = "RL hurts"
    elif lo <= 0 <= hi:
        primary = "No measurable effect"
    else:
        primary = ("Positive but below the pre-registered threshold (CI excludes 0, but "
                   f"Δ < +{100 * HELP_MIN_DELTA:.0f} pts or McNemar p ≥ 0.05) — inconclusive")
    guards = {}
    for g in ("mathvista", "mmmu"):
        if g not in res:
            guards[g] = "not evaluated"
            continue
        r = res[g]
        glo, ghi = r["ci"]["ci_lo"], r["ci"]["ci_hi"]
        if ghi < 0:
            guards[g] = f"confirmed drop: Δ {pct(r['delta'])} pts, CI [{pct(glo)}, {pct(ghi)}]"
        else:
            ruled = f"drops larger than {abs(100 * glo):.1f} pts are ruled out" if glo < 0 else "no drop at all within the CI"
            guards[g] = f"no detectable transfer cost (Δ {pct(r['delta'])} pts, CI [{pct(glo)}, {pct(ghi)}]); {ruled}"
    cost = any(v.startswith("confirmed drop") for v in guards.values())
    final = "Helps in-domain, costs transfer" if helps and cost else primary
    return {"final": final, "primary": primary, "helps": helps, "transfer_cost": cost, "guardrails": guards}


# ── Training log ──────────────────────────────────────────────────────────────

def training_health(log: List[dict]) -> dict:
    if not log:
        return {}
    z = [r.get("frac_reward_zero_std") for r in log if r.get("frac_reward_zero_std") is not None]
    rw = [r.get("reward") for r in log if r.get("reward") is not None]
    ln = [r.get("completions/mean_length") for r in log if r.get("completions/mean_length") is not None]
    fm = [r.get("rewards/format_reward/mean") for r in log if r.get("rewards/format_reward/mean") is not None]
    k = max(1, min(25, len(rw) // 4))
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    return {
        "steps": len(log), "zero_std_mean": mean(z), "share_steps_zero_std_gt_0.6": mean([x > 0.6 for x in z]),
        "had_signal": mean(z) <= 0.6,
        "reward_first": mean(rw[:k]), "reward_last": mean(rw[-k:]), "window": k,
        "length_first": mean(ln[:k]), "length_last": mean(ln[-k:]),
        "format_mean": mean(fm), "format_min": min(fm) if fm else None,
        "clipped_mean": mean([r.get("completions/clipped_ratio", 0) for r in log]),
        "sec_per_step_mean": mean([r["sec_per_step"] for r in log if "sec_per_step" in r]),
    }


# ── Figures ───────────────────────────────────────────────────────────────────

def figures(out: Path, res: Dict[str, dict], log: List[dict], curve: List[dict],
            proc: Dict[str, Dict[str, dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. forest plot
    benches = [b for b in BENCHES if b in res][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(benches) + 1.2))
    for y, b in enumerate(benches):
        r = res[b]
        lo, hi = 100 * r["ci"]["ci_lo"], 100 * r["ci"]["ci_hi"]
        ax.plot([lo, hi], [y, y], color="#3b6fb6", lw=2)
        ax.plot(100 * r["delta"], y, "o", color="#3b6fb6" if b != "geoqa_test" else "#b6503b", ms=8)
    ax.axvline(0, color="#888", lw=1, ls="--")
    ax.set_yticks(range(len(benches)), [NAMES[b] for b in benches])
    ax.set_xlabel("Δ accuracy, GRPO − SFT (pts), 95% CI")
    ax.set_title("E4.2 pilot: GRPO vs SFT (GeoQA+ CI resamples diagrams)")
    fig.tight_layout()
    fig.savefig(out / "fig_delta_forest.png", dpi=150)
    plt.close(fig)

    # 2. training curves
    if log:
        steps = [r["step"] for r in log]
        keys = [("reward", "mean reward"), ("frac_reward_zero_std", "share of zero-variance groups"),
                ("completions/mean_length", "mean completion length (tokens)"),
                ("rewards/format_reward/mean", "format reward")]
        fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
        for ax, (k, lab) in zip(axs.flat, keys):
            v = [r.get(k) for r in log]
            ax.plot(steps, v, color="#9bb7dd", lw=1)
            w = 10
            roll = [sum(x for x in v[max(0, i - w + 1): i + 1] if x is not None) /
                    max(1, sum(1 for x in v[max(0, i - w + 1): i + 1] if x is not None)) for i in range(len(v))]
            ax.plot(steps, roll, color="#1f4e8c", lw=2, label="10-step mean")
            if k == "frac_reward_zero_std":
                ax.axhline(0.6, color="#b6503b", ls="--", lw=1, label="60% warning level")
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("step")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_training_curves.png", dpi=150)
        plt.close(fig)

    # 3. learning curve
    if curve:
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [c["step"] for c in curve]
        ys = [100 * c["acc"] for c in curve]
        err = [[100 * (c["acc"] - c["ci"][0]) for c in curve], [100 * (c["ci"][1] - c["acc"]) for c in curve]]
        ax.errorbar(xs, ys, yerr=err, fmt="o-", color="#1f4e8c", capsize=4)
        ax.set_xlabel("GRPO step (0 = SFT)")
        ax.set_ylabel("GeoQA+ test accuracy (%)")
        ax.set_title("Learning curve (Wilson 95% CI)")
        fig.tight_layout()
        fig.savefig(out / "fig_learning_curve.png", dpi=150)
        plt.close(fig)

    # 4. length
    if "geoqa_test" in proc.get("sft", {}):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for tag, col in (("sft", "#9bb7dd"), ("grpo", "#b6503b")):
            lens = proc[tag]["geoqa_test"]["_lens"]
            axs[0].hist(lens, bins=30, alpha=0.6, color=col, label=tag.upper())
        axs[0].set_xlabel("response length (tokens), GeoQA+ test")
        axs[0].set_ylabel("items")
        axs[0].legend()
        width = 0.38
        for k, (tag, col) in enumerate((("sft", "#9bb7dd"), ("grpo", "#b6503b"))):
            q = proc[tag]["geoqa_test"]["acc_by_length_quartile"]
            axs[1].bar([i + (k - 0.5) * width for i in range(4)], [100 * (x or 0) for x in q],
                       width=width, color=col, label=tag.upper())
        axs[1].set_xticks(range(4), ["Q1 (short)", "Q2", "Q3", "Q4 (long)"])
        axs[1].set_ylabel("accuracy (%)")
        axs[1].set_title("Accuracy by response-length quartile (per model)")
        axs[1].set_ylim(0, 105)
        axs[1].legend(loc="lower right", ncol=2)
        fig.tight_layout()
        fig.savefig(out / "fig_length.png", dpi=150)
        plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = base_argparser("E4.2 Task 7 — report and pre-registered verdict (put --set last)")
    p.add_argument("--sft-tag", default="sft")
    p.add_argument("--grpo-tag", default="grpo_s42")
    p.add_argument("--ckpts", default="grpo_s42_ckpt50:50,grpo_s42_ckpt100:100",
                   help="tag:step pairs for the learning curve (GeoQA+ only)")
    p.add_argument("--final-step", type=int, default=None, help="default: grpo.max_steps")
    p.add_argument("--grpo-run", default=None, help="GRPO run dir with train_log.jsonl "
                                                    "(default: <output_root>/e4_2/e4_2_grpo_s42)")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--instruct-tag", default="instruct",
                   help="eval tag of the Instruct model (no adapter); compared if present")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])

    root = Path(cfg["output_root"]) / "e4_2"
    eval_dir = root / "eval"
    out = Path(args.out_dir) if args.out_dir else root / "report"
    out.mkdir(parents=True, exist_ok=True)
    run = Path(args.grpo_run) if args.grpo_run else root / "e4_2_grpo_s42"
    final_step = args.final_step or int(cfg["grpo"]["max_steps"])

    # ── comparisons ──
    res, proc = {}, {"sft": {}, "grpo": {}}
    rows_by_bench: Dict[str, tuple] = {}
    for b in BENCHES:
        sft = load_rows(eval_dir / args.sft_tag / f"eval_{b}.jsonl")
        grpo = load_rows(eval_dir / args.grpo_tag / f"eval_{b}.jsonl")
        if not sft or not grpo:
            print(f"[report] {b}: missing in {'SFT' if not sft else 'GRPO'} — skipped")
            continue
        res[b] = compare(b, sft, grpo, args.n_boot)
        rows_by_bench[b] = (sft, grpo)
        res[b]["extraction"] = extraction_split(b, res[b], sft, grpo, args.n_boot)
        if b == "mathvista":
            res[b]["subsets"] = mathvista_subsets(res[b], sft, args.n_boot, grpo_rows=grpo)
        for tag, rows, corr in (("sft", sft, res[b]["a"]), ("grpo", grpo, res[b]["b"])):
            m = process_metrics(rows, dict(zip(res[b]["ids"], corr)))
            m["_lens"] = [rows[i].get("n_new_tokens", 0) for i in res[b]["ids"]]
            proc[tag][b] = m
    if "geoqa_test" not in res:
        sys.exit("✗  primary endpoint (geoqa_test) missing for one of the models — nothing to decide")
    v = verdict(res)

    # ── learning curve ──
    curve = [{"step": 0, "tag": args.sft_tag, "acc": res["geoqa_test"]["acc_sft"], "ci": res["geoqa_test"]["ci_sft"]}]
    for pair in [x for x in args.ckpts.split(",") if x.strip()]:
        tag, step = pair.split(":")
        rows = load_rows(eval_dir / tag / "eval_geoqa_test.jsonl")
        if rows:
            if set(rows) != set(res["geoqa_test"]["ids"]):
                print(f"[report] ⚠ {tag}: GeoQA+ ids differ from SFT — left out of the learning curve")
                continue
            sc = score_rows("geoqa_test", rows)
            k = sum(sc.values())
            curve.append({"step": int(step), "tag": tag, "acc": k / len(sc), "ci": wilson_ci(k, len(sc))})
    curve.append({"step": final_step, "tag": args.grpo_tag, "acc": res["geoqa_test"]["acc_grpo"],
                  "ci": res["geoqa_test"]["ci_grpo"]})
    curve.sort(key=lambda c: c["step"])

    # ── training log ──
    log_path = run / "train_log.jsonl"
    log = [json.loads(l) for l in open(log_path) if l.strip()] if log_path.is_file() else []
    health = training_health(log)

    # ── outputs ──
    figures(out, res, log, curve, proc)
    write_tables(out, res)
    write_flips(out, res, eval_dir, args)
    if res.get("mathvista", {}).get("subsets"):
        m = res["mathvista"]
        write_mathvista_subsets(out, m["subsets"], m["wrong_to_right"] - m["right_to_wrong"])
    write_extraction_split(out, res)
    inst_dir = eval_dir / args.instruct_tag
    comp = instruct_comparison(rows_by_bench, inst_dir, args.n_boot) if inst_dir.is_dir() else {}
    if comp:
        write_instruct_comparison(out, comp, res)
    write_verdict(out, res, v, health, curve)
    write_summary(out, res, v, health, curve, proc, cfg, args, eval_dir)
    if comp:
        summ = json.loads((out / "summary.json").read_text())
        summ["instruct_comparison"] = comp
        (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
        g = comp.get("geoqa_test")
        line = ("- Context (not pre-registered, see instruct_comparison.md): Instruct model with the same harness"
                + (f"; GeoQA+ (lenient scorer for all three) Instruct {100 * g['acc_instruct']:.1f}% → SFT "
                   f"{100 * g['acc_sft']:.1f}% → GRPO {100 * g['acc_grpo']:.1f}%, Δ GRPO − Instruct "
                   f"{pct(g['delta_grpo'])} pts [{pct(g['delta_grpo_ci'][0])}, {pct(g['delta_grpo_ci'][1])}]" if g else "")
                + ".\n")
        vt = (out / "verdict.md").read_text()
        vt = vt.replace("\n*One seed:", line + "\n*One seed:", 1)
        (out / "verdict.md").write_text(vt)
    print((out / "verdict.md").read_text())
    print(f"→ report written to {out}")


def write_tables(out: Path, res: Dict[str, dict]) -> None:
    head = ["benchmark", "role", "n", "SFT acc", "SFT 95% CI", "GRPO acc", "GRPO 95% CI",
            "Δ (pts)", "Δ 95% CI", "CI method", "right→wrong", "wrong→right", "McNemar p"]
    rows = []
    for b in BENCHES:
        if b not in res:
            continue
        r = res[b]
        rows.append([NAMES[b], r["role"], r["n"], f"{100 * r['acc_sft']:.1f}",
                     f"[{100 * r['ci_sft'][0]:.1f}, {100 * r['ci_sft'][1]:.1f}]", f"{100 * r['acc_grpo']:.1f}",
                     f"[{100 * r['ci_grpo'][0]:.1f}, {100 * r['ci_grpo'][1]:.1f}]", pct(r["delta"]),
                     f"[{pct(r['ci']['ci_lo'])}, {pct(r['ci']['ci_hi'])}]",
                     "bootstrap over diagrams" if b == "geoqa_test" else "bootstrap over items",
                     r["right_to_wrong"], r["wrong_to_right"],
                     f"{r['mcnemar_p']:.3f}" if b == "geoqa_test" else f"({r['mcnemar_p']:.3f}, not tested)"])
    with open(out / "results_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    md += "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
    (out / "results_table.md").write_text(md)


def write_flips(out: Path, res: Dict[str, dict], eval_dir: Path, args) -> None:
    r = res["geoqa_test"]
    sft = load_rows(eval_dir / args.sft_tag / "eval_geoqa_test.jsonl")
    grpo = load_rows(eval_dir / args.grpo_tag / "eval_geoqa_test.jsonl")
    r2w = [i for i, x, y in zip(r["ids"], r["a"], r["b"]) if x and not y]
    w2r = [i for i, x, y in zip(r["ids"], r["a"], r["b"]) if y and not x]
    rng = random.Random(0)
    lines = [f"# GeoQA+ test flips (SFT → GRPO)\n",
             f"- right → wrong: **{len(r2w)}**  ·  wrong → right: **{len(w2r)}**  ·  "
             f"McNemar p = {r['mcnemar_p']:.3f}\n"]
    for title, ids in (("Wrong → right (GRPO fixed)", w2r), ("Right → wrong (GRPO broke)", r2w)):
        lines.append(f"\n## {title}\n")
        for i in rng.sample(ids, min(3, len(ids))):
            q = sft[i]["question"]
            lines.append(f"\n### `{i}` · {(sft[i].get('metadata') or {}).get('image', '')} · label **{sft[i]['gt_answer']}**\n")
            lines.append("```\n" + q.strip() + "\n```\n")
            lines.append(f"- SFT CONCLUSION: `{(extract_conclusion(sft[i]['response']) or '—').strip()[:200]}`\n")
            lines.append(f"- GRPO CONCLUSION: `{(extract_conclusion(grpo[i]['response']) or '—').strip()[:200]}`\n")
    (out / "flips.md").write_text("".join(lines))


def write_verdict(out: Path, res, v, health, curve) -> None:
    p = res["geoqa_test"]
    c = p["ci"]
    lines = [
        "# E4.2 pilot verdict (pre-registered rule)\n",
        f"\n**{v['final']}.**\n",
        f"\n- Primary endpoint, GeoQA+ held-out test (n = {p['n']} items on {c['n_clusters']} diagrams): "
        f"SFT {100 * p['acc_sft']:.1f}% → GRPO {100 * p['acc_grpo']:.1f}%, "
        f"Δ = {pct(p['delta'])} pts, 95% CI [{pct(c['ci_lo'])}, {pct(c['ci_hi'])}] (bootstrap over diagrams; "
        f"item bootstrap [{pct(p['boot_item']['ci_lo'])}, {pct(p['boot_item']['ci_hi'])}]), "
        f"exact McNemar p = {p['mcnemar_p']:.3f} ({p['wrong_to_right']} wrong→right vs {p['right_to_wrong']} right→wrong).\n",
        f"- Smallest effect this test could detect with 80% power: ≈ {100 * p['detectable_effect']:.1f} pts.\n",
    ]
    x = p.get("extraction")
    if x:
        lines.append(f"- Format vs reasoning (descriptive, see extraction_split.md): {x['fixed_via_extraction']} of the "
                     f"{p['wrong_to_right']} fixes were answers SFT stated unreadably, {x['broken_via_extraction']} of the "
                     f"{p['right_to_wrong']} breaks were answers GRPO stated unreadably (unreadable: SFT "
                     f"{100 * x['no_answer_sft']:.1f}%, GRPO {100 * x['no_answer_grpo']:.1f}%). Readable-only Δ = "
                     f"{pct(x['readable_delta'])} pts, 95% CI [{pct(x['readable_ci_lo'])}, {pct(x['readable_ci_hi'])}], "
                     f"McNemar p = {x['readable_mcnemar_p']:.3f} ({x['readable_wrong_to_right']} vs "
                     f"{x['readable_right_to_wrong']}).\n")
    for g, txt in v["guardrails"].items():
        lines.append(f"- {NAMES[g]} guardrail: {txt}.\n")
    geo = next((x for x in res.get("mathvista", {}).get("subsets", []) if x["subset"] == "GeoQA+-sourced"), None)
    rest = next((x for x in res.get("mathvista", {}).get("subsets", []) if x["subset"] == "not GeoQA+-sourced"), None)
    if geo and rest:
        lines.append(f"- MathVista by source (exploratory, see mathvista_subsets.md): GeoQA+-sourced items "
                     f"(n = {geo['n']}) Δ {pct(geo['delta'])} pts [{pct(geo['ci_lo'])}, {pct(geo['ci_hi'])}], "
                     f"net {geo['net_items']:+d} items; all other items (n = {rest['n']}) Δ {pct(rest['delta'])} pts "
                     f"[{pct(rest['ci_lo'])}, {pct(rest['ci_hi'])}], net {rest['net_items']:+d} items.\n")
    if "mathvision" in res:
        m = res["mathvision"]
        lines.append(f"- MathVision (secondary, trend only): Δ {pct(m['delta'])} pts, "
                     f"CI [{pct(m['ci']['ci_lo'])}, {pct(m['ci']['ci_hi'])}].\n")
    if health:
        lines.append(f"- Training signal: zero-variance groups {100 * health['zero_std_mean']:.0f}% on average "
                     f"({'below' if health['had_signal'] else 'ABOVE'} the 60% warning level); "
                     f"format reward mean {health['format_mean']:.2f}; mean completion length "
                     f"{health['length_first']:.0f} → {health['length_last']:.0f} tokens "
                     f"(first vs last {health['window']} steps).\n")
    lines.append("- Learning curve (GeoQA+ test): " + ", ".join(
        f"step {c_['step']} {100 * c_['acc']:.1f}%" for c_ in curve) + ".\n")
    mism = {b: r["batch_size_mismatch"] for b, r in res.items() if r["batch_size_mismatch"]}
    if mism:
        lines.append(f"- ⚠ Items evaluated with a different batch size in the two runs (adds decoding noise): {mism}.\n")
    lines.append("\n*One seed: pilot evidence only. The roadmap gate needs three seeds.*\n")
    (out / "verdict.md").write_text("".join(lines))


def write_summary(out, res, v, health, curve, proc, cfg, args, eval_dir) -> None:
    def clean(r):
        return {k: v_ for k, v_ in r.items() if k not in ("ids", "a", "b")}
    meta = {}
    for tag in [args.sft_tag, args.grpo_tag] + [x.split(":")[0] for x in args.ckpts.split(",") if x.strip()]:
        f = eval_dir / tag / "meta.json"
        if f.is_file():
            m = json.loads(f.read_text())
            meta[tag] = {k: m.get(k) for k in ("adapter", "limit", "git_commit", "torch", "transformers", "peft", "timestamp")}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit, "verdict": v,
        "results": {b: clean(r) for b, r in res.items()}, "training_health": health,
        "learning_curve": curve,
        "process_metrics": {t: {b: {k: v_ for k, v_ in m.items() if k != "_lens"} for b, m in d.items()}
                            for t, d in proc.items()},
        "eval_runs": meta, "grpo_config": cfg.get("grpo"), "eval_config": cfg.get("eval_e4_2"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
