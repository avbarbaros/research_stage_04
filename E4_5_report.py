#!/usr/bin/env python3
"""
E4_5_report.py — E4.5 Task 4: statistics, figures and the pre-registered verdict
for the early-answer probe (docs/E4_5_PLAN.md). CPU only.

Reads <output_root>/e4_5/probe/<tag>/probe_geoqa_test.jsonl for SFT and GRPO, the
original answers in <output_root>/e4_2/eval/<tag>/eval_geoqa_test.jsonl, and (if present)
the Part A audit. Writes <output_root>/e4_5/report/: verdict.md, summary.json,
examples.md, fig_probe_curve.png.

Primary endpoint per model: Δ_tail = acc(final answer) − acc(forced answer at 75%),
paired over the 400 GeoQA+ test items, 95% CI by bootstrap over the 225 diagrams,
exact McNemar test.

Usage:
    python E4_5_report.py --set output_root=$OUT
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from common.config import base_argparser, load_config
from common.overthinking import FRACTIONS
from common.stats import detectable_effect, discordant, mcnemar_exact, paired_bootstrap, wilson_ci

MODELS = {"sft": "SFT", "grpo_s42": "SFT + GRPO"}
MARGIN = 0.03          # "redundant tail" needs the CI to exclude a gain of 3 points or more
N_BOOT = 10_000


def tail_verdict(lo: float, hi: float, margin: float = MARGIN) -> str:
    """Pre-registered verdict from the 95% CI of Δ_tail = acc(final) − acc(75%)."""
    if hi < 0:
        return "Overthinking: the end of the reasoning hurts"
    if lo > 0:
        return "Reasoning used to the end"
    if hi < margin:
        return "Redundant tail"
    return "Inconclusive"


def _load_jsonl(path: Path) -> List[dict]:
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def load_probe(root: Path, tag: str) -> Dict[str, Dict]:
    """item id → {"c": {frac: 0/1}, "letter": {frac: letter}, "final": 0/1, "final_letter", "image", "kept"}."""
    items: Dict[str, Dict] = {}
    for r in _load_jsonl(root / "e4_5" / "probe" / tag / "probe_geoqa_test.jsonl"):
        md = r["metadata"]
        it = items.setdefault(md["base_id"], {"c": {}, "letter": {}, "kept": {}, "final": md["orig_correct"],
                                              "final_letter": md["orig_letter"], "image": md["image"],
                                              "choices": md["choices"], "gt": r["gt_answer"],
                                              "n_reasoning_tokens": md["n_reasoning_tokens"]})
        it["c"][md["frac"]] = r["correct"]
        it["letter"][md["frac"]] = r["forced_letter"]
        it["kept"][md["frac"]] = md["kept_tokens"]
    return {i: v for i, v in items.items() if len(v["c"]) == len(FRACTIONS)}


def _ci_line(d: Dict) -> str:
    return f"{100 * d['delta']:+.1f} [{100 * d['ci_lo']:+.1f}, {100 * d['ci_hi']:+.1f}]"


def paired(a: List[float], b: List[float], clusters: List[str]) -> Dict:
    """Δ = mean(b) − mean(a) with bootstrap over diagrams; McNemar when both are 0/1."""
    bt = paired_bootstrap(a, b, n=N_BOOT, seed=0, clusters=clusters)
    if all(x in (0, 1) for x in a + b):
        n_ab, n_ba = discordant(a, b)
        bt.update({"a_only": n_ab, "b_only": n_ba, "p": mcnemar_exact(n_ab, n_ba)})
    bt["detectable"] = detectable_effect(bt["se"])
    return bt


def analyse_model(items: Dict[str, Dict]) -> Dict:
    ids = sorted(items)
    cl = [items[i]["image"] for i in ids]
    c = {f: [items[i]["c"][f] for i in ids] for f in FRACTIONS}
    final = [items[i]["final"] for i in ids]
    n = len(ids)
    acc = {}
    for f in FRACTIONS:
        k = sum(c[f])
        acc[f"{f:.2f}"] = {"acc": k / n, "ci": wilson_ci(k, n),
                           "kept_tokens": sum(items[i]["kept"][f] for i in ids) / n,
                           "no_answer": sum(items[i]["letter"][f] is None for i in ids) / n,
                           "agrees_with_final": sum(items[i]["letter"][f] == items[i]["final_letter"]
                                                    for i in ids) / n}
    acc["final"] = {"acc": sum(final) / n, "ci": wilson_ci(sum(final), n)}
    tail = paired(c[0.75], final, cl)
    steps = {}
    seq = list(FRACTIONS[:-1]) + ["final"]
    for x, y in zip(seq[:-1], seq[1:]):
        a = c[x]
        b = final if y == "final" else c[y]
        steps[f"{x}->{y}"] = paired(a, b, cl)
    abandoned = [int(items[i]["c"][0.5] and items[i]["c"][0.75] and not items[i]["final"]) for i in ids]
    late_fix = [int(not items[i]["c"][0.5] and not items[i]["c"][0.75] and items[i]["final"]) for i in ids]
    any_before = [int(any(items[i]["c"][f] for f in FRACTIONS[:-1]) and not items[i]["final"]) for i in ids]
    return {
        "n_items": n, "n_diagrams": len(set(cl)), "accuracy": acc,
        "tail": tail, "verdict": tail_verdict(tail["ci_lo"], tail["ci_hi"]),
        "tail_forced100": paired(c[0.75], c[1.0], cl),
        "reasoning_gain": paired(c[0.0], final, cl),
        "steps": steps,
        "abandoned_correct": sum(abandoned), "late_fix": sum(late_fix),
        "abandoned_vs_late_p": mcnemar_exact(sum(abandoned), sum(late_fix)),
        "correct_earlier_final_wrong": sum(any_before),
        "_per_item": {"ids": ids, "clusters": cl, "tail": [y - x for x, y in zip(c[0.75], final)],
                      "abandoned": abandoned, "late_fix": late_fix},
        "mean_reasoning_tokens": sum(items[i]["n_reasoning_tokens"] for i in ids) / n,
    }


def compare_models(a: Dict, b: Dict) -> Dict:
    """GRPO − SFT on the items both have: Δ_tail, abandoned and late-fix rates (bootstrap over diagrams)."""
    ia = dict(zip(a["_per_item"]["ids"], range(len(a["_per_item"]["ids"]))))
    ib = dict(zip(b["_per_item"]["ids"], range(len(b["_per_item"]["ids"]))))
    ids = sorted(set(ia) & set(ib))
    cl = [a["_per_item"]["clusters"][ia[i]] for i in ids]
    out = {"n_items": len(ids)}
    for key in ("tail", "abandoned", "late_fix"):
        out[key] = paired_bootstrap([a["_per_item"][key][ia[i]] for i in ids],
                                    [b["_per_item"][key][ib[i]] for i in ids], n=N_BOOT, seed=0, clusters=cl)
    return out


def figures(out: Path, res: Dict[str, Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = {"sft": "#5b8fd0", "grpo_s42": "#b6503b"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for tag, r in res.items():
        a = r["accuracy"]
        xs = [100 * f for f in FRACTIONS]
        ys = [100 * a[f"{f:.2f}"]["acc"] for f in FRACTIONS]
        lo = [100 * (a[f"{f:.2f}"]["acc"] - a[f"{f:.2f}"]["ci"][0]) for f in FRACTIONS]
        hi = [100 * (a[f"{f:.2f}"]["ci"][1] - a[f"{f:.2f}"]["acc"]) for f in FRACTIONS]
        axs[0].errorbar(xs, ys, yerr=[lo, hi], fmt="o-", color=cols[tag], capsize=3, label=MODELS[tag])
        axs[0].plot([100], [100 * a["final"]["acc"]], "D", color=cols[tag], ms=7, mfc="white")
        kt = [a[f"{f:.2f}"]["kept_tokens"] for f in FRACTIONS]
        axs[1].plot(kt, ys, "o-", color=cols[tag], label=MODELS[tag])
        axs[2].plot(xs, [100 * a[f"{f:.2f}"]["agrees_with_final"] for f in FRACTIONS], "o-", color=cols[tag],
                    label=MODELS[tag])
    axs[0].set_xlabel("share of the model's own reasoning kept (%)")
    axs[0].set_ylabel("GeoQA+ test accuracy (%)")
    axs[0].set_title("Forced answer vs reasoning kept\n(◇ = original final answer; Wilson 95% CI)", fontsize=10)
    axs[1].set_xlabel("reasoning tokens kept (mean)")
    axs[1].set_ylabel("accuracy (%)")
    axs[1].set_title("Same curve against absolute tokens", fontsize=10)
    axs[2].set_xlabel("share of the model's own reasoning kept (%)")
    axs[2].set_ylabel("forced answer = final answer (%)")
    axs[2].set_title("When does the model commit to its final answer?", fontsize=10)
    for ax in axs:
        ax.set_ylim(0, 105)
    for ax in axs:
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig_probe_curve.png", dpi=150)
    plt.close(fig)


def write_examples(out: Path, root: Path, items: Dict[str, Dict[str, Dict]], k: int = 8) -> None:
    """Abandoned-correct cases (right at 50% and 75%, final wrong) with the original reasoning."""
    L = ["# E4.5 — examples of abandoned correct answers\n",
         "Forced answer right at 50% and 75% of the reasoning, original final answer wrong.\n"]
    for tag, its in items.items():
        rows = {r["id"]: r for r in _load_jsonl(root / "e4_2" / "eval" / tag / "eval_geoqa_test.jsonl")}
        cases = [i for i, v in sorted(its.items()) if v["c"][0.5] and v["c"][0.75] and not v["final"]][:k]
        L.append(f"\n## {MODELS[tag]} ({len(cases)} shown)\n")
        for i in cases:
            v = its[i]
            seq = " → ".join(f"{int(100 * f)}%: {v['letter'][f]}" for f in FRACTIONS)
            L.append(f"### `{i[:8]}` · label **{v['gt']}** · final **{v['final_letter']}** · forced {seq}\n")
            L.append("```\n" + rows.get(i, {}).get("response", "").strip() + "\n```\n")
    (out / "examples.md").write_text("\n".join(L) + "\n")


def write_verdict(out: Path, res: Dict[str, Dict], cmp: Optional[Dict], audit_path: Path) -> str:
    L = ["# E4.5 — early-answer probe: verdict\n",
         "GeoQA+ held-out test. Each model's own greedy answer is cut after 0/25/50/75/100% of its "
         "reasoning tokens, `<CONCLUSION>` is forced and the model writes only the conclusion (strict scorer). "
         "Paired over items; 95% CIs by bootstrap over diagrams; exact McNemar tests.\n",
         "## Primary endpoint (pre-registered): Δ_tail = acc(final) − acc(75%)\n",
         "| Model | n (diagrams) | acc(75%) | acc(final) | Δ_tail [95% CI] | McNemar p | Verdict |",
         "|---|---|---:|---:|---|---:|---|"]
    for tag, r in res.items():
        t = r["tail"]
        L.append(f"| {MODELS[tag]} | {r['n_items']} ({r['n_diagrams']}) | {100 * r['accuracy']['0.75']['acc']:.1f}% | "
                 f"{100 * r['accuracy']['final']['acc']:.1f}% | **{_ci_line(t)}** | {t['p']:.2g} | **{r['verdict']}** |")
    L += ["\n## Accuracy by share of reasoning kept\n",
          "| Model | 0% | 25% | 50% | 75% | 100% (forced) | final (original) | mean reasoning tokens |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, r in res.items():
        a = r["accuracy"]
        cells = [f"{100 * a[f'{f:.2f}']['acc']:.1f}%" for f in FRACTIONS]
        L.append(f"| {MODELS[tag]} | " + " | ".join(cells) + f" | {100 * a['final']['acc']:.1f}% | "
                 f"{r['mean_reasoning_tokens']:.0f} |")
    L += ["\n| Model | forced answer = final answer at 0 / 25 / 50 / 75 / 100% | no answer at 0 / 25 / 50 / 75 / 100% |",
          "|---|---|---|"]
    for tag, r in res.items():
        a = r["accuracy"]
        L.append(f"| {MODELS[tag]} | " + " / ".join(f"{100 * a[f'{f:.2f}']['agrees_with_final']:.0f}" for f in FRACTIONS)
                 + "% | " + " / ".join(f"{100 * a[f'{f:.2f}']['no_answer']:.1f}" for f in FRACTIONS) + "% |")
    L += ["\n## Secondary (CIs, not tested for the verdict)\n",
          "| Model | reasoning gain: final − 0% | 0→25% | 25→50% | 50→75% | 75%→final | 75→100% forced (sensitivity) |",
          "|---|---|---|---|---|---|---|"]
    for tag, r in res.items():
        s = r["steps"]
        L.append(f"| {MODELS[tag]} | {_ci_line(r['reasoning_gain'])} | {_ci_line(s['0.0->0.25'])} | "
                 f"{_ci_line(s['0.25->0.5'])} | {_ci_line(s['0.5->0.75'])} | {_ci_line(s['0.75->final'])} | "
                 f"{_ci_line(r['tail_forced100'])} |")
    L += ["\n| Model | abandoned correct (right at 50% and 75%, final wrong) | late fixes (wrong at 50% and 75%, "
          "final right) | McNemar p | right at some cut, final wrong |", "|---|---:|---:|---:|---:|"]
    for tag, r in res.items():
        L.append(f"| {MODELS[tag]} | {r['abandoned_correct']} | {r['late_fix']} | {r['abandoned_vs_late_p']:.2g} | "
                 f"{r['correct_earlier_final_wrong']} |")
    if cmp:
        L += [f"\n**GRPO − SFT** (paired, {cmp['n_items']} items, bootstrap over diagrams): "
              f"Δ_tail {_ci_line(cmp['tail'])} pts; abandoned-correct rate {_ci_line(cmp['abandoned'])} pts; "
              f"late-fix rate {_ci_line(cmp['late_fix'])} pts."]
    if audit_path.is_file():
        L.append(f"\nPart A (length audit of all models and benchmarks): `{audit_path}`.")
    L.append("\nFigure: `fig_probe_curve.png`; abandoned-correct examples: `examples.md`.")
    text = "\n".join(L) + "\n"
    (out / "verdict.md").write_text(text)
    return text


def main() -> None:
    p = base_argparser("E4.5 — early-answer probe report (put --set last)")
    p.add_argument("--tags", nargs="+", default=list(MODELS))
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])
    root = Path(cfg["output_root"])
    out = root / "e4_5" / "report"
    out.mkdir(parents=True, exist_ok=True)

    items = {t: load_probe(root, t) for t in args.tags}
    res = {t: analyse_model(v) for t, v in items.items()}
    cmp = compare_models(res["sft"], res["grpo_s42"]) if {"sft", "grpo_s42"} <= set(res) else None
    figures(out, res)
    write_examples(out, root, items)
    text = write_verdict(out, res, cmp, root / "e4_5" / "audit" / "audit.md")
    clean = {t: {k: v for k, v in r.items() if not k.startswith("_")} for t, r in res.items()}
    (out / "summary.json").write_text(json.dumps({"models": clean, "grpo_minus_sft": cmp}, indent=2, default=str))
    print(text + f"→ {out}")


if __name__ == "__main__":
    main()
