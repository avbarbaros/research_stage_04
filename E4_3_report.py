#!/usr/bin/env python3
"""
E4_3_report.py — E4.3: cold start (SFT → GRPO, the E4.2 run) vs RL-only (GRPO
from the Instruct model). Statistics, figures and the pre-registered verdict
(docs/E4_3_PLAN.md).

All models are read from E4_2_eval.py outputs (same harness, items, batches).
GeoQA+ is scored with the LENIENT rule for every model (identical to the
strict rule whenever a CONCLUSION block exists), because the RL-only and
Instruct models may answer in free text.

Primary:   Δ = acc(cold start) − acc(RL-only) on GeoQA+, CI over diagrams, McNemar.
             Cold start helps                Δ ≥ +3, CI lower > 0, p < 0.05
             Positive but below threshold    CI lower > 0, but Δ < +3 or p ≥ 0.05
             No measurable benefit           CI contains 0
             RL-only is better               CI upper < 0
Secondary: RL-only − Instruct on every benchmark (guardrail wording for
           MathVista / MMMU), format-vs-reasoning split, format adoption,
           length, learning and training curves of both runs.

Outputs in <output_root>/e4_3/report/: verdict.md, results_table.md/.csv,
fig_learning_curves.png, fig_training_curves.png, summary.json

Usage (put --set last):
    python E4_3_report.py --set output_root=$OUT
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from common.config import base_argparser, load_config
from common.rewards import is_correct_lenient, predicted_letter_lenient
from common.stats import detectable_effect, discordant, mcnemar_exact, paired_bootstrap, wilson_ci
from E4_2_report import BENCHES, HELP_MIN_DELTA, NAMES, load_rows, pct, training_health

MODELS = ["instruct", "sft", "cold", "rlonly"]
LABELS = {"instruct": "Instruct", "sft": "SFT", "cold": "Cold start (SFT → GRPO)", "rlonly": "RL-only (GRPO)"}


def scorer(bench: str) -> Callable[[dict], int]:
    if bench == "geoqa_test":
        return lambda r: int(is_correct_lenient(r["response"], r["gt_answer"], r["metadata"]["choices"]))
    from E4_2_eval import SCORERS
    return lambda r: int(bool(SCORERS[bench](r)))


def found_fn(bench: str) -> Callable[[dict], bool]:
    if bench == "geoqa_test":
        return lambda r: predicted_letter_lenient(r["response"], r["metadata"]["choices"]) is not None
    from E4_2_eval import _answer_found
    return lambda r: _answer_found(bench, r)


def paired(bench: str, ids: List[str], ra: Dict[str, dict], rb: Dict[str, dict], n_boot: int) -> dict:
    """Δ = acc(B) − acc(A) with CI (GeoQA+ over diagrams), McNemar, and the readability split."""
    sc, fd = scorer(bench), found_fn(bench)
    a, b = [sc(ra[i]) for i in ids], [sc(rb[i]) for i in ids]
    clusters = [(ra[i].get("metadata") or {}).get("image", i) for i in ids] if bench == "geoqa_test" else None
    bt = paired_bootstrap(a, b, n=n_boot, seed=0, clusters=clusters)
    rw, wr = discordant(a, b)
    fa, fb = [fd(ra[i]) for i in ids], [fd(rb[i]) for i in ids]
    fixed_ex = [y and not x and not f for x, y, f in zip(a, b, fa)]
    broken_ex = [x and not y and not g for x, y, g in zip(a, b, fb)]
    b_read = [x if (fe or be) else y for x, y, fe, be in zip(a, b, fixed_ex, broken_ex)]
    br = paired_bootstrap(a, b_read, n=n_boot, seed=0, clusters=clusters)
    rrw, rwr = discordant(a, b_read)
    return {"delta": bt["delta"], "ci_lo": bt["ci_lo"], "ci_hi": bt["ci_hi"], "se": bt["se"],
            "ci_over": "diagrams" if clusters else "items", "right_to_wrong": rw, "wrong_to_right": wr,
            "mcnemar_p": mcnemar_exact(rw, wr), "detectable_effect": detectable_effect(bt["se"]),
            "fixed_via_extraction": sum(fixed_ex), "broken_via_extraction": sum(broken_ex),
            "readable_delta": br["delta"], "readable_ci_lo": br["ci_lo"], "readable_ci_hi": br["ci_hi"],
            "readable_mcnemar_p": mcnemar_exact(rrw, rwr)}


def model_stats(bench: str, ids: List[str], rows: Dict[str, dict]) -> dict:
    sc, fd = scorer(bench), found_fn(bench)
    k = sum(sc(rows[i]) for i in ids)
    n = len(ids)
    return {"acc": k / n, "ci": wilson_ci(k, n), "no_answer": sum(not fd(rows[i]) for i in ids) / n,
            "tags_ok": sum(bool(rows[i].get("tags_ok")) for i in ids) / n,
            "mean_tokens": sum(rows[i].get("n_new_tokens", 0) for i in ids) / n,
            "hit_limit": sum(bool(rows[i].get("hit_limit")) for i in ids) / n}


def verdict(primary: dict) -> str:
    d, lo, hi, p = primary["delta"], primary["ci_lo"], primary["ci_hi"], primary["mcnemar_p"]
    if d >= HELP_MIN_DELTA and lo > 0 and p < 0.05:
        return "Cold start helps"
    if hi < 0:
        return "RL-only is better"
    if lo <= 0 <= hi:
        return "No measurable benefit of the cold start"
    return (f"Positive but below the pre-registered threshold (CI excludes 0, but Δ < +{100 * HELP_MIN_DELTA:.0f} "
            "pts or McNemar p ≥ 0.05) — inconclusive")


def guardrail(x: dict) -> str:
    if x["ci_hi"] < 0:
        return f"confirmed drop: Δ {pct(x['delta'])} pts, CI [{pct(x['ci_lo'])}, {pct(x['ci_hi'])}]"
    ruled = (f"drops larger than {abs(100 * x['ci_lo']):.1f} pts are ruled out" if x["ci_lo"] < 0
             else "no drop at all within the CI")
    return f"no detectable transfer cost (Δ {pct(x['delta'])} pts, CI [{pct(x['ci_lo'])}, {pct(x['ci_hi'])}]); {ruled}"


def curve(eval_dir: Path, step0_tag: str, pairs: List[tuple], final_tag: str, final_step: int,
          ids: List[str]) -> List[dict]:
    out = []
    for tag, step in [(step0_tag, 0)] + pairs + [(final_tag, final_step)]:
        rows = load_rows(eval_dir / tag / "eval_geoqa_test.jsonl")
        if rows and set(rows) == set(ids):
            k = sum(scorer("geoqa_test")(rows[i]) for i in ids)
            out.append({"step": step, "tag": tag, "acc": k / len(ids), "ci": wilson_ci(k, len(ids))})
        elif rows:
            print(f"[e4_3] ⚠ {tag}: GeoQA+ ids differ — left out of the learning curve")
    return out


def figures(out: Path, curves: Dict[str, List[dict]], logs: Dict[str, List[dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"cold": "#1f4e8c", "rlonly": "#b6503b"}

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for k, c in curves.items():
        if not c:
            continue
        xs, ys = [p["step"] for p in c], [100 * p["acc"] for p in c]
        err = [[100 * (p["acc"] - p["ci"][0]) for p in c], [100 * (p["ci"][1] - p["acc"]) for p in c]]
        ax.errorbar(xs, ys, yerr=err, fmt="o-", capsize=4, color=colours[k], label=LABELS[k])
    ax.set_xlabel("GRPO step (0 = starting policy: SFT for cold start, Instruct for RL-only)")
    ax.set_ylabel("GeoQA+ test accuracy, lenient (%)")
    ax.set_title("E4.3 learning curves (Wilson 95% CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curves.png", dpi=150)
    plt.close(fig)

    if any(logs.values()):
        keys = [("reward", "mean reward"), ("frac_reward_zero_std", "share of zero-variance groups"),
                ("completions/mean_length", "mean completion length (tokens)"),
                ("completions/clipped_ratio", "share of truncated completions")]
        fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
        for ax, (key, lab) in zip(axs.flat, keys):
            for k, log in logs.items():
                if not log:
                    continue
                steps = [r["step"] for r in log]
                v = [r.get(key) or 0 for r in log]
                roll = [sum(v[max(0, i - 9): i + 1]) / len(v[max(0, i - 9): i + 1]) for i in range(len(v))]
                ax.plot(steps, v, color=colours[k], alpha=0.25, lw=1)
                ax.plot(steps, roll, color=colours[k], lw=2, label=f"{LABELS[k]} (10-step mean)")
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("step")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_training_curves.png", dpi=150)
        plt.close(fig)


def main() -> None:
    p = base_argparser("E4.3 report — cold start vs RL-only (put --set last)")
    p.add_argument("--instruct-tag", default="instruct")
    p.add_argument("--sft-tag", default="sft")
    p.add_argument("--cold-tag", default="grpo_s42")
    p.add_argument("--rlonly-tag", default="rlonly_s42")
    p.add_argument("--cold-ckpts", default="grpo_s42_ckpt50:50,grpo_s42_ckpt100:100")
    p.add_argument("--rlonly-ckpts", default="rlonly_s42_ckpt50:50,rlonly_s42_ckpt100:100")
    p.add_argument("--cold-run", default=None, help="default: <output_root>/e4_2/e4_2_grpo_s42")
    p.add_argument("--rlonly-run", default=None, help="default: <output_root>/e4_3/e4_3_rlonly_s42")
    p.add_argument("--n-boot", type=int, default=10_000)
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])

    root = Path(cfg["output_root"])
    eval_dir = root / "e4_2" / "eval"
    out = root / "e4_3" / "report"
    out.mkdir(parents=True, exist_ok=True)
    tags = {"instruct": args.instruct_tag, "sft": args.sft_tag, "cold": args.cold_tag, "rlonly": args.rlonly_tag}
    final_step = int(cfg["grpo"]["max_steps"])

    results: Dict[str, dict] = {}
    for b in BENCHES:
        rows = {m: load_rows(eval_dir / t / f"eval_{b}.jsonl") for m, t in tags.items()}
        missing = [m for m in ("instruct", "cold", "rlonly") if not rows[m]]
        if missing:
            print(f"[e4_3] {b}: missing {missing} — skipped")
            continue
        ids = sorted(rows["cold"])
        bad = [m for m, r in rows.items() if r and set(r) != set(ids)]
        if bad:
            sys.exit(f"✗  {b}: item ids of {bad} differ from the cold-start run — evaluate all models with "
                     "E4_2_eval.py and the same settings")
        results[b] = {
            "n": len(ids), "ids": ids,
            "models": {m: model_stats(b, ids, r) for m, r in rows.items() if r},
            "cold_minus_rlonly": paired(b, ids, rows["rlonly"], rows["cold"], args.n_boot),
            "rlonly_minus_instruct": paired(b, ids, rows["instruct"], rows["rlonly"], args.n_boot),
            "cold_minus_instruct": paired(b, ids, rows["instruct"], rows["cold"], args.n_boot),
            "batch_size_mismatch": sum(1 for i in ids if len({rows[m][i].get("batch_size") for m in rows
                                                               if rows[m]}) > 1),
        }
    if "geoqa_test" not in results:
        sys.exit("✗  GeoQA+ results missing for Instruct, cold start or RL-only — nothing to decide")

    prim = results["geoqa_test"]["cold_minus_rlonly"]
    v = verdict(prim)
    guards = {g: guardrail(results[g]["rlonly_minus_instruct"]) for g in ("mathvista", "mmmu") if g in results}

    ids = results["geoqa_test"]["ids"]
    parse = lambda s_: [(x.split(":")[0], int(x.split(":")[1])) for x in s_.split(",") if x.strip()]
    curves = {"cold": curve(eval_dir, args.sft_tag, parse(args.cold_ckpts), args.cold_tag, final_step, ids),
              "rlonly": curve(eval_dir, args.instruct_tag, parse(args.rlonly_ckpts), args.rlonly_tag, final_step, ids)}
    runs = {"cold": Path(args.cold_run) if args.cold_run else root / "e4_2" / "e4_2_grpo_s42",
            "rlonly": Path(args.rlonly_run) if args.rlonly_run else root / "e4_3" / "e4_3_rlonly_s42"}
    logs = {k: ([json.loads(l) for l in open(r / "train_log.jsonl") if l.strip()]
                if (r / "train_log.jsonl").is_file() else []) for k, r in runs.items()}
    health = {k: training_health(lg) for k, lg in logs.items()}

    figures(out, curves, logs)
    write_tables(out, results)
    write_verdict(out, results, v, guards, curves, health)
    summary = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "verdict": v, "guardrails": guards,
               "results": {b: {k: x for k, x in r.items() if k != "ids"} for b, r in results.items()},
               "learning_curves": curves, "training_health": health, "tags": tags}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print((out / "verdict.md").read_text())
    print(f"→ report written to {out}")


def write_tables(out: Path, results: Dict[str, dict]) -> None:
    head = ["benchmark", "n", "Instruct", "SFT", "Cold start", "RL-only", "Δ cold − RL-only [95% CI]", "p",
            "Δ RL-only − Instruct [95% CI]", "p"]
    rows = []
    for b in BENCHES:
        if b not in results:
            continue
        r, m = results[b], results[b]["models"]
        c, s = r["cold_minus_rlonly"], r["rlonly_minus_instruct"]
        acc = lambda k: f"{100 * m[k]['acc']:.1f}" if k in m else "—"
        rows.append([NAMES[b] + (" (lenient)" if b == "geoqa_test" else ""), r["n"], acc("instruct"), acc("sft"),
                     acc("cold"), acc("rlonly"),
                     f"{pct(c['delta'])} [{pct(c['ci_lo'])}, {pct(c['ci_hi'])}]", f"{c['mcnemar_p']:.3f}",
                     f"{pct(s['delta'])} [{pct(s['ci_lo'])}, {pct(s['ci_hi'])}]", f"{s['mcnemar_p']:.3f}"])
    with open(out / "results_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    md += "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows)
    md += ("\n| benchmark | model | no answer | tags ok | mean tokens | hit 1,024 limit |\n"
           "|---|---|---:|---:|---:|---:|\n")
    for b in BENCHES:
        if b in results:
            for k in MODELS:
                if k in results[b]["models"]:
                    x = results[b]["models"][k]
                    md += (f"| {NAMES[b]} | {LABELS[k]} | {100 * x['no_answer']:.1f}% | {100 * x['tags_ok']:.1f}% | "
                           f"{x['mean_tokens']:.0f} | {100 * x['hit_limit']:.1f}% |\n")
    (out / "results_table.md").write_text(md)


def write_verdict(out: Path, results, v, guards, curves, health) -> None:
    g = results["geoqa_test"]
    c, s, m = g["cold_minus_rlonly"], g["rlonly_minus_instruct"], g["models"]
    lines = [
        "# E4.3 verdict: cold start vs RL-only (pre-registered rule, docs/E4_3_PLAN.md)\n",
        f"\n**{v}.**\n",
        f"\n- Primary, GeoQA+ held-out test (n = {g['n']}, lenient scorer for every model): cold start "
        f"{100 * m['cold']['acc']:.1f}% vs RL-only {100 * m['rlonly']['acc']:.1f}%, Δ = {pct(c['delta'])} pts, "
        f"95% CI [{pct(c['ci_lo'])}, {pct(c['ci_hi'])}] (bootstrap over diagrams), exact McNemar p = "
        f"{c['mcnemar_p']:.3f} ({c['wrong_to_right']} items only the cold start got right vs "
        f"{c['right_to_wrong']} only RL-only got right).\n",
        f"- Smallest effect this comparison could detect with 80% power: ≈ {100 * c['detectable_effect']:.1f} pts.\n",
        f"- Readability split (descriptive): readable-only Δ = {pct(c['readable_delta'])} pts "
        f"[{pct(c['readable_ci_lo'])}, {pct(c['readable_ci_hi'])}], p = {c['readable_mcnemar_p']:.3f} "
        f"({c['fixed_via_extraction']} cold-start wins and {c['broken_via_extraction']} RL-only wins are "
        "answers the other model stated unreadably).\n",
        f"- Does RL alone help? RL-only − Instruct on GeoQA+: Δ = {pct(s['delta'])} pts "
        f"[{pct(s['ci_lo'])}, {pct(s['ci_hi'])}], p = {s['mcnemar_p']:.3f}; readable-only "
        f"{pct(s['readable_delta'])} [{pct(s['readable_ci_lo'])}, {pct(s['readable_ci_hi'])}]. For reference, cold start − "
        f"Instruct: {pct(g['cold_minus_instruct']['delta'])} pts.\n",
    ]
    for b, txt in guards.items():
        lines.append(f"- {NAMES[b]} guardrail (RL-only − Instruct): {txt}.\n")
    if "mathvision" in results:
        x = results["mathvision"]["rlonly_minus_instruct"]
        lines.append(f"- MathVision (trend only), RL-only − Instruct: Δ {pct(x['delta'])} pts "
                     f"[{pct(x['ci_lo'])}, {pct(x['ci_hi'])}].\n")
    r = m["rlonly"]
    lines.append(f"- RL-only behaviour on GeoQA+: four-tag format in {100 * r['tags_ok']:.0f}% of answers, "
                 f"mean {r['mean_tokens']:.0f} tokens (Instruct {m['instruct']['mean_tokens']:.0f}, cold start "
                 f"{m['cold']['mean_tokens']:.0f}), unreadable {100 * r['no_answer']:.1f}%, hit the token limit "
                 f"{100 * r['hit_limit']:.1f}%.\n")
    for k, cv in curves.items():
        if cv:
            lines.append(f"- Learning curve, {LABELS[k]}: " + ", ".join(f"step {p_['step']} {100 * p_['acc']:.1f}%"
                                                                    for p_ in cv) + ".\n")
    h = health.get("rlonly") or {}
    if h:
        lines.append(f"- RL-only training: zero-variance groups {100 * h['zero_std_mean']:.0f}% on average "
                     f"({'below' if h['had_signal'] else 'ABOVE'} the 60% warning level), truncated completions "
                     f"{100 * h['clipped_mean']:.1f}%, mean length {h['length_first']:.0f} → {h['length_last']:.0f} tokens.\n")
    mism = {b: x["batch_size_mismatch"] for b, x in results.items() if x["batch_size_mismatch"]}
    if mism:
        lines.append(f"- ⚠ Items run with different batch sizes across models: {mism}.\n")
    lines.append("\n*One seed per arm: pilot evidence only.*\n")
    (out / "verdict.md").write_text("".join(lines))


if __name__ == "__main__":
    main()
