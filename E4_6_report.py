#!/usr/bin/env python3
"""
E4_6_report.py — E4.6 out-of-domain transfer: statistics, figure and the pre-registered
verdicts (docs/E4_6_PLAN.md). CPU only; reads <output_root>/e4_2/eval/<tag>/eval_<bench>.jsonl.

  --part-a   MathVista testmini by task, from the existing outputs of Instruct, SFT, GRPO
             and RL-only (no GPU). → e4_6/report/part_a.md, part_a.json
  (default)  Part A plus the transfer ladder (Geometry3K, ChartQA, AI2D, POPE) for whichever
             models have outputs. → e4_6/report/verdict.md, summary.json, fig_ladder.png

Primary contrast on every rung: Δ = GRPO − SFT, paired over items (POPE: bootstrap over
images, each image carries several questions), exact McNemar test.

Usage:
    python E4_6_report.py --part-a --set output_root=$OUT
    python E4_6_report.py --set output_root=$OUT
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

from common.config import base_argparser, load_config
from common.stats import detectable_effect, discordant, mcnemar_exact, paired_bootstrap, wilson_ci

MODELS = {"instruct": "Instruct", "sft": "SFT", "grpo_s42": "SFT + GRPO", "rlonly_s42": "RL-only"}
LADDER = [("geometry3k", "Near: Geometry3K"), ("chartqa", "Mid: ChartQA"),
          ("ai2d", "Mid–far: AI2D"), ("pope", "Far: POPE")]
CONTRASTS = [("sft", "grpo_s42", "GRPO − SFT"), ("instruct", "sft", "SFT − Instruct"),
             ("instruct", "grpo_s42", "GRPO − Instruct"), ("instruct", "rlonly_s42", "RL-only − Instruct")]
N_BOOT = 10_000


# ── Verdict rules (pre-registered) ────────────────────────────────────────────

def near_verdict(delta: float, lo: float, hi: float, p: float) -> str:
    """Geometry3K, E4.2 thresholds."""
    if hi < 0:
        return "Negative transfer"
    if lo > 0 and delta >= 0.03 and p < 0.05:
        return "RL gain transfers to new geometry"
    if lo > 0:
        return "Positive but below threshold"
    return "No measurable transfer"


def guardrail_verdict(lo: float, hi: float) -> str:
    """ChartQA, AI2D, POPE, worded as the E4.2 guardrails."""
    if lo > 0:
        return "Transfer gain"
    if hi < 0:
        return "Confirmed cost"
    return f"No detectable change (drops larger than {100 * abs(lo):.1f} pts ruled out)"


# ── Loading and scoring ───────────────────────────────────────────────────────

def _load(path: Path) -> Dict[str, dict]:
    with open(path) as fh:
        return {r["id"]: r for r in (json.loads(l) for l in fh if l.strip())}


def load_bench(eval_root: Path, bench: str, tags: List[str]) -> Dict[str, Dict[str, dict]]:
    rows = {}
    for t in tags:
        f = eval_root / t / f"eval_{bench}.jsonl"
        if f.is_file():
            rows[t] = _load(f)
    return rows


def _scorer(bench: str) -> Callable[[dict], bool]:
    from E4_2_eval import SCORERS
    return SCORERS[bench]


def _found(bench: str) -> Callable[[dict], bool]:
    from E4_2_eval import _answer_found
    return lambda r: _answer_found(bench, r)


def contrast(a_rows: Dict[str, dict], b_rows: Dict[str, dict], score, found, ids: List[str],
             clusters: Optional[List[str]]) -> Dict:
    a = [int(score(a_rows[i])) for i in ids]
    b = [int(score(b_rows[i])) for i in ids]
    bt = paired_bootstrap(a, b, n=N_BOOT, seed=0, clusters=clusters)
    n_ab, n_ba = discordant(a, b)
    fa = {i: found(a_rows[i]) for i in ids}
    fb = {i: found(b_rows[i]) for i in ids}
    fixed_x = sum(1 for k, i in enumerate(ids) if b[k] and not a[k] and not fa[i])
    broken_x = sum(1 for k, i in enumerate(ids) if a[k] and not b[k] and not fb[i])
    read = [k for k, i in enumerate(ids) if fa[i] and fb[i]]
    read_bt = (paired_bootstrap([a[k] for k in read], [b[k] for k in read], n=N_BOOT, seed=0,
                                clusters=[clusters[k] for k in read] if clusters else None) if read else None)
    return {**bt, "acc_a": sum(a) / len(a), "acc_b": sum(b) / len(b), "a_only": n_ab, "b_only": n_ba,
            "p": mcnemar_exact(n_ab, n_ba), "detectable": detectable_effect(bt["se"]),
            "fixed_via_extraction": fixed_x, "broken_via_extraction": broken_x,
            "readable_only": read_bt, "n_readable": len(read)}


def model_stats(rows: Dict[str, dict], ids: List[str], score, found, bench: str) -> Dict:
    c = [int(score(rows[i])) for i in ids]
    k, n = sum(c), len(ids)
    out = {"n": n, "acc": k / n, "ci": wilson_ci(k, n),
           "no_answer": sum(not found(rows[i]) for i in ids) / n,
           "mean_tokens": sum(rows[i].get("n_new_tokens", 0) for i in ids) / n,
           "hit_limit": sum(bool(rows[i].get("hit_limit")) for i in ids) / n,
           "tags_ok": sum(bool(rows[i].get("tags_ok")) for i in ids) / n}
    if bench == "pope":
        from common.scoring_logic import extract_yes_no
        pred = [extract_yes_no(rows[i]["response"]) for i in ids]
        gt = [rows[i]["gt_answer"].strip().lower() for i in ids]
        tp = sum(p == "yes" and g == "yes" for p, g in zip(pred, gt))
        fp = sum(p == "yes" and g == "no" for p, g in zip(pred, gt))
        fn = sum(p != "yes" and g == "yes" for p, g in zip(pred, gt))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out.update({"f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                    "yes_ratio": sum(p == "yes" for p in pred) / n, "precision": prec, "recall": rec})
    return out


def _clusters(bench: str, rows: Dict[str, dict], ids: List[str]) -> Optional[List[str]]:
    if bench == "pope":
        return [(rows[i].get("metadata") or {}).get("image_source") or i for i in ids]
    return None


def _ci(d: Dict) -> str:
    return f"{100 * d['delta']:+.1f} [{100 * d['ci_lo']:+.1f}, {100 * d['ci_hi']:+.1f}]"


# ── Part A: MathVista by task ─────────────────────────────────────────────────

def part_a(eval_root: Path, tags: List[str]) -> Dict:
    rows = load_bench(eval_root, "mathvista", tags)
    if "sft" not in rows:
        return {}
    ids_all = sorted(set.intersection(*(set(r) for r in rows.values())))
    score, found = _scorer("mathvista"), _found("mathvista")
    meta = {i: rows["sft"][i].get("metadata") or {} for i in ids_all}
    groups = [("all", ids_all),
              ("GeoQA+-sourced", [i for i in ids_all if "geoqa" in str(meta[i].get("source", "")).lower()]),
              ("not GeoQA+-sourced", [i for i in ids_all if "geoqa" not in str(meta[i].get("source", "")).lower()])]
    for t in sorted({str(m.get("task") or "unknown") for m in meta.values()}):
        groups.append((f"task: {t}", [i for i in ids_all if str(meta[i].get("task") or "unknown") == t]))
    # Geometry problem solving by source: MathVista's Geometry3K items are multiple choice, so
    # "Geometry3K-sourced" here vs the free-form Geometry3K rung separates source from answer format.
    gps = [i for i in ids_all if str(meta[i].get("task") or "") == "geometry problem solving"]
    for s in sorted({str(meta[i].get("source") or "unknown") for i in gps}):
        sub = [i for i in gps if str(meta[i].get("source") or "unknown") == s]
        if len(sub) >= 15:
            groups.append((f"geometry problem solving · source: {s}", sub))
    out = {}
    for name, ids in groups:
        if not ids:
            continue
        acc = {m: sum(int(score(rows[m][i])) for i in ids) / len(ids) for m in rows}
        cons = {lab: contrast(rows[a], rows[b], score, found, ids, None)
                for a, b, lab in CONTRASTS if a in rows and b in rows}
        out[name] = {"n": len(ids), "acc": acc, "contrasts": cons}
    return out


def write_part_a(res: Dict, path: Path) -> str:
    models = [m for m in MODELS if any(m in g["acc"] for g in res.values())]
    labs = [lab for _, _, lab in CONTRASTS if any(lab in g["contrasts"] for g in res.values())]
    L = ["# E4.6 Part A — MathVista testmini by task (existing outputs)\n",
         "Exploratory, descriptive: subsets defined by MathVista's own metadata, item-level bootstrap 95% CIs, "
         "no multiplicity correction. GRPO was trained on GeoQA+ only.\n",
         "| Subset | n | " + " | ".join(MODELS[m] for m in models) + " | " + " | ".join(labs) + " |",
         "|---|---:|" + "---:|" * len(models) + "---|" * len(labs)]
    star = lambda c: _ci(c) + ("*" if c["ci_lo"] > 0 or c["ci_hi"] < 0 else "")
    for name, g in res.items():
        cells = [f"{100 * g['acc'][m]:.1f}%" for m in models]
        cs = [star(g["contrasts"][lab]) if lab in g["contrasts"] else "–" for lab in labs]
        L.append(f"| {name} | {g['n']} | " + " | ".join(cells) + " | " + " | ".join(cs) + " |")
    L += ["\n## Readability split, GRPO − SFT\n",
          "Flips caused only by answer extraction (the losing model's answer could not be read), and Δ on items "
          "where both answers were readable.\n",
          "| Subset | wrong→right | of which via extraction | right→wrong | of which via extraction | "
          "readable-only Δ [95% CI] (n) |", "|---|---:|---:|---:|---:|---|"]
    for name, g in res.items():
        c = g["contrasts"].get("GRPO − SFT")
        if c:
            ro = c["readable_only"]
            L.append(f"| {name} | {c['b_only']} | {c['fixed_via_extraction']} | {c['a_only']} | "
                     f"{c['broken_via_extraction']} | {star(ro) if ro else '–'} ({c['n_readable']}) |")
    L.append("\n\\* CI excludes 0 (descriptive; many subsets, no correction).")
    text = "\n".join(L) + "\n"
    path.write_text(text)
    return text


# ── Geometry3K diagnostics (exploratory, not part of the verdict) ─────────────

def _g3k_gt(r: dict) -> Optional[float]:
    from common.scoring_logic import math_value
    gt = (r.get("metadata") or {}).get("gt_value")
    return math_value(r["gt_answer"]) if gt is None else float(gt)


def g3k_outcome(r: dict) -> str:
    """right (≤1%) / near miss (1–5%) / wrong value / no answer."""
    from common.scoring_logic import extract_geometry3k
    pred, gt = extract_geometry3k(r["response"]), _g3k_gt(r)
    if pred is None or gt is None:
        return "no answer"
    err = abs(pred) if gt == 0 else abs(pred - gt) / abs(gt)
    return "right" if err <= 0.01 else "near miss" if err <= 0.05 else "wrong value"


def g3k_diagnostics(rows: Dict[str, Dict[str, dict]], ids: List[str]) -> Dict:
    from common.scoring_logic import score_geometry3k
    found = _found("geometry3k")
    s5 = lambda r: score_geometry3k(r["response"], r["gt_answer"], r.get("metadata") or {}, tol=0.05)
    out = {"outcomes": {m: {k: sum(g3k_outcome(r[i]) == k for i in ids) for k in
                            ("right", "near miss", "wrong value", "no answer")} for m, r in rows.items()}}
    if {"sft", "grpo_s42"} <= set(rows):
        out["tol5"] = contrast(rows["sft"], rows["grpo_s42"], s5, found, ids, None)
        is_int = {i: (g := _g3k_gt(rows["sft"][i])) is not None and abs(g - round(g)) < 1e-9 for i in ids}
        score = _scorer("geometry3k")
        out["by_type"] = {}
        for lab, sub in (("integer answer", [i for i in ids if is_int[i]]),
                         ("non-integer answer", [i for i in ids if not is_int[i]])):
            if sub:
                out["by_type"][lab] = contrast(rows["sft"], rows["grpo_s42"], score, found, sub, None)
                out["by_type"][lab]["n"] = len(sub)
    return out


# ── Part B: ladder ────────────────────────────────────────────────────────────

def ladder(eval_root: Path, tags: List[str]) -> Dict:
    out = {}
    for bench, label in LADDER:
        rows = load_bench(eval_root, bench, tags)
        if not {"sft", "grpo_s42"} <= set(rows):
            continue
        ids = sorted(set.intersection(*(set(r) for r in rows.values())))
        score, found = _scorer(bench), _found(bench)
        cl = _clusters(bench, rows["sft"], ids)
        res = {"label": label, "n": len(ids), "n_clusters": len(set(cl)) if cl else len(ids),
               "models": {m: model_stats(r, ids, score, found, bench) for m, r in rows.items()},
               "contrasts": {}}
        for a, b, lab in CONTRASTS:
            if a in rows and b in rows:
                res["contrasts"][lab] = contrast(rows[a], rows[b], score, found, ids, cl)
        p = res["contrasts"]["GRPO − SFT"]
        res["verdict"] = (near_verdict(p["delta"], p["ci_lo"], p["ci_hi"], p["p"]) if bench == "geometry3k"
                          else guardrail_verdict(p["ci_lo"], p["ci_hi"]))
        if bench == "geometry3k":
            res["diagnostics"] = g3k_diagnostics(rows, ids)
        out[bench] = res
    return out


def write_verdict(lad: Dict, pa: Dict, path: Path) -> str:
    L = ["# E4.6 — out-of-domain transfer: verdict\n",
         "GRPO was trained on GeoQA+ geometry only. Primary contrast on every rung: Δ = GRPO − SFT, paired over "
         "items, 95% bootstrap CI (POPE: resampling images), exact McNemar test. Every model scored with the same "
         "lenient rule (CONCLUSION block if present, else the free-text answer).\n",
         "## Primary contrast and pre-registered verdicts\n",
         "| Rung | n | SFT | GRPO | Δ GRPO − SFT [95% CI] | McNemar p | Detectable | Verdict |",
         "|---|---:|---:|---:|---|---:|---:|---|"]
    for b, r in lad.items():
        c = r["contrasts"]["GRPO − SFT"]
        L.append(f"| {r['label']} | {r['n']} | {100 * c['acc_a']:.1f}% | {100 * c['acc_b']:.1f}% | **{_ci(c)}** | "
                 f"{c['p']:.2g} | ±{100 * c['detectable']:.1f} | **{r['verdict']}** |")
    L += ["\n## All models and secondary contrasts\n",
          "| Rung | " + " | ".join(MODELS.values()) + " | SFT − Instruct | GRPO − Instruct | RL-only − Instruct |",
          "|---|" + "---:|" * len(MODELS) + "---|---|---|"]
    for b, r in lad.items():
        accs = [f"{100 * r['models'][m]['acc']:.1f}%" if m in r["models"] else "–" for m in MODELS]
        cs = [(_ci(r["contrasts"][lab]) if lab in r["contrasts"] else "–")
              for lab in ("SFT − Instruct", "GRPO − Instruct", "RL-only − Instruct")]
        L.append(f"| {r['label']} | " + " | ".join(accs) + " | " + " | ".join(cs) + " |")
    L += ["\n## Process: no answer / mean tokens / hit 1,024 limit / four tags\n",
          "| Rung | Model | no answer | mean tokens | hit limit | tags ok |", "|---|---|---:|---:|---:|---:|"]
    for b, r in lad.items():
        for m, s in r["models"].items():
            L.append(f"| {r['label']} | {MODELS.get(m, m)} | {100 * s['no_answer']:.1f}% | {s['mean_tokens']:.0f} | "
                     f"{100 * s['hit_limit']:.1f}% | {100 * s['tags_ok']:.0f}% |")
    if "pope" in lad:
        L += ["\n## POPE detail\n", "| Model | accuracy | F1 | precision | recall | yes-ratio (50.0% true) |",
              "|---|---:|---:|---:|---:|---:|"]
        for m, s in lad["pope"]["models"].items():
            L.append(f"| {MODELS.get(m, m)} | {100 * s['acc']:.1f}% | {100 * s['f1']:.1f} | {100 * s['precision']:.1f} | "
                     f"{100 * s['recall']:.1f} | {100 * s['yes_ratio']:.1f}% |")
    L += ["\n## Readability split, GRPO − SFT\n",
          "| Rung | wrong→right | of which fixed via extraction | right→wrong | of which broken via extraction | "
          "readable-only Δ [95% CI] (n) |", "|---|---:|---:|---:|---:|---|"]
    for b, r in lad.items():
        c = r["contrasts"]["GRPO − SFT"]
        ro = c["readable_only"]
        L.append(f"| {r['label']} | {c['b_only']} | {c['fixed_via_extraction']} | {c['a_only']} | "
                 f"{c['broken_via_extraction']} | {(_ci(ro) if ro else '–')} ({c['n_readable']}) |")
    dg = lad.get("geometry3k", {}).get("diagnostics")
    if dg:
        L += ["\n## Geometry3K diagnostics (exploratory, not part of the verdict)\n",
              "| Model | right (≤1%) | near miss (1–5%) | wrong value | no answer |", "|---|---:|---:|---:|---:|"]
        for m, o in dg["outcomes"].items():
            L.append(f"| {MODELS.get(m, m)} | " + " | ".join(str(o[k]) for k in
                     ("right", "near miss", "wrong value", "no answer")) + " |")
        if "tol5" in dg:
            t = dg["tol5"]
            L += ["", "| GRPO − SFT | n | SFT | GRPO | Δ [95% CI] | McNemar p |", "|---|---:|---:|---:|---|---:|",
                  f"| 5% tolerance (plan's sensitivity check) | {lad['geometry3k']['n']} | {100 * t['acc_a']:.1f}% | "
                  f"{100 * t['acc_b']:.1f}% | {_ci(t)} | {t['p']:.2g} |"]
            for lab, c in dg["by_type"].items():
                L.append(f"| {lab} (1%) | {c['n']} | {100 * c['acc_a']:.1f}% | {100 * c['acc_b']:.1f}% | "
                         f"{_ci(c)} | {c['p']:.2g} |")
    if pa:
        L.append("\nPart A (MathVista by task): `part_a.md`.")
    L.append("\nFigure: `fig_ladder.png`.")
    text = "\n".join(L) + "\n"
    path.write_text(text)
    return text


def figure(out: Path, lad: Dict, pa: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(r["label"], r["contrasts"]) for r in lad.values()]
    for name in ("task: geometry problem solving", "task: figure question answering",
                 "task: textbook question answering", "task: visual question answering"):
        if name in pa:
            rows.append((f"MathVista {name[6:]} (n={pa[name]['n']})", pa[name]["contrasts"]))
    if not rows:
        return
    rows = rows[::-1]
    cols = {"GRPO − SFT": "#b6503b", "GRPO − Instruct": "#5b8fd0"}
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 2.0))
    for y, (lab, cons) in enumerate(rows):
        for k, (cl, col) in enumerate(cols.items()):
            c = cons.get(cl)
            if not c:
                continue
            yy = y + (0.15 if k == 0 else -0.15)
            ax.plot([100 * c["ci_lo"], 100 * c["ci_hi"]], [yy, yy], color=col, lw=2)
            ax.plot(100 * c["delta"], yy, "o", color=col, ms=6, label=cl if y == 0 else None)
    ax.axvline(0, color="#888", lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel("Δ accuracy (pts), 95% CI")
    ax.set_title("E4.6 transfer ladder: RL trained on GeoQA+ geometry only")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig_ladder.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = base_argparser("E4.6 — transfer report (put --set last)")
    p.add_argument("--part-a", action="store_true", help="only MathVista by task from existing outputs")
    p.add_argument("--tags", nargs="+", default=list(MODELS))
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])
    root = Path(cfg["output_root"])
    eval_root = root / "e4_2" / "eval"
    out = root / "e4_6" / "report"
    out.mkdir(parents=True, exist_ok=True)

    pa = part_a(eval_root, args.tags)
    text = write_part_a(pa, out / "part_a.md") if pa else "no MathVista outputs found\n"
    (out / "part_a.json").write_text(json.dumps(pa, indent=2))
    if args.part_a:
        print(text + f"→ {out}")
        return
    lad = ladder(eval_root, args.tags)
    if not lad:
        print(text + "\nno transfer-benchmark outputs for both SFT and GRPO yet")
        return
    figure(out, lad, pa)
    print(write_verdict(lad, pa, out / "verdict.md") + f"→ {out}")
    (out / "summary.json").write_text(json.dumps({"ladder": lad, "part_a": pa}, indent=2, default=str))


if __name__ == "__main__":
    main()
