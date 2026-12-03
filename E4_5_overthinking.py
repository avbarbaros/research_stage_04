#!/usr/bin/env python3
"""
E4_5_overthinking.py — E4.5: accuracy vs reasoning length (docs/E4_5_PLAN.md).

Subcommands
  audit          Part A, CPU only. Length audit of every existing evaluation output
                 (<output_root>/e4_2/eval/<tag>/eval_<bench>.jsonl): length and truncation,
                 accuracy by length quartile, accuracy by length within difficulty bins
                 (difficulty = share of the OTHER main models that got the item right), and
                 within-item sign tests (items where exactly one of two models is right:
                 is the right answer the shorter one?). → <output_root>/e4_5/audit/
  probe          Part B, GPU. Early-answer probe on the GeoQA+ test: each model's own greedy
                 answer is cut at reasoning fractions 0/25/50/75/100%, <CONCLUSION> is forced and
                 the model writes only the conclusion (greedy, ≤ 32 tokens). Resumable.
                 → <output_root>/e4_5/probe/<tag>/probe_geoqa_test.jsonl
  probe-summary  CPU. Validity check (f = 100% reproduces the original answer on ≥ 95% of
                 items) and accuracy / no-answer rate per fraction.

Usage:
    python E4_5_overthinking.py audit --set output_root=$OUT
    python E4_5_overthinking.py probe --tag sft --limit 20 --set output_root=$OUT        # smoke test
    python E4_5_overthinking.py probe --tag grpo_s42 --set output_root=$OUT              # full (400 items)
    python E4_5_overthinking.py probe-summary --tag grpo_s42 --set output_root=$OUT
The adapter of a probed tag is read from that tag's E4.2 eval meta.json, so the probe uses
exactly the model that wrote the answers it cuts.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path
from typing import Dict, List, Optional

from common.config import base_argparser, load_config
from common.overthinking import (FRACTIONS, difficulty_bin, forced_text, loo_difficulty, make_probes,
                                 reasoning_tokens_est, shorter_wins)
from common.rewards import is_correct_lenient, predicted_letter
from common.stats import mcnemar_exact, wilson_ci

BENCHES = ["geoqa_test", "mathvista", "mmmu", "mathvision"]
BENCH_NAMES = {"geoqa_test": "GeoQA+ test", "mathvista": "MathVista", "mmmu": "MMMU", "mathvision": "MathVision"}
MAIN_MODELS = {"instruct": "Instruct", "sft": "SFT", "grpo_s42": "SFT + GRPO", "rlonly_s42": "RL-only"}
EXTRA_MODELS = {"grpo_s42_ckpt50": "GRPO step 50", "grpo_s42_ckpt100": "GRPO step 100"}
PAIRS = [("sft", "grpo_s42"), ("instruct", "sft"), ("instruct", "grpo_s42"),
         ("instruct", "rlonly_s42"), ("rlonly_s42", "grpo_s42")]


def _load_jsonl(path: Path) -> List[dict]:
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _pct(x: Optional[float]) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


# ── Part A: audit ─────────────────────────────────────────────────────────────

def _correct(bench: str, row: dict) -> int:
    """GeoQA+: lenient rule for every model (as E4.3; identical to strict when a CONCLUSION exists)."""
    if bench == "geoqa_test":
        return int(is_correct_lenient(row["response"], row["gt_answer"], row["metadata"]["choices"]))
    from E4_2_eval import SCORERS
    return int(SCORERS[bench](row))


def _quartile_acc(ids: List[str], lens: Dict[str, float], cor: Dict[str, int]) -> List[Optional[float]]:
    s = sorted(lens[i] for i in ids)
    n = len(s)
    cuts = [s[int(q * (n - 1))] for q in (0.25, 0.5, 0.75)]
    qa = [[0, 0] for _ in range(4)]
    for i in ids:
        q = sum(lens[i] > c for c in cuts)
        qa[q][0] += 1
        qa[q][1] += cor[i]
    return [b / a if a else None for a, b in qa]


def audit_bench(bench: str, rows: Dict[str, Dict[str, dict]]) -> Dict:
    cor = {m: {i: _correct(bench, r) for i, r in rs.items()} for m, rs in rows.items()}
    lens = {m: {i: float(r.get("n_new_tokens", 0)) for i, r in rs.items()} for m, rs in rows.items()}
    main_cor = {m: c for m, c in cor.items() if m in MAIN_MODELS}
    out: Dict = {"models": {}, "sign_tests": {}}
    for m, rs in rows.items():
        ids = sorted(rs)
        L = [lens[m][i] for i in ids]
        rt = [x for x in (reasoning_tokens_est(rs[i]) for i in ids) if x is not None]
        # difficulty bins from the other main models; short / long = below / above the model's
        # own median length within the bin
        bins: Dict[str, Dict[str, List[int]]] = {}
        for b in ("easy", "medium", "hard"):
            bi = [i for i in ids if difficulty_bin(loo_difficulty(main_cor, m, i)) == b]
            if not bi:
                continue
            med = st.median(lens[m][i] for i in bi)
            bins[b] = {"n": len(bi),
                       "short": [cor[m][i] for i in bi if lens[m][i] <= med],
                       "long": [cor[m][i] for i in bi if lens[m][i] > med],
                       "median_tokens": med}
        out["models"][m] = {
            "n": len(ids), "acc": sum(cor[m][i] for i in ids) / len(ids),
            "mean_tokens": st.mean(L), "median_tokens": st.median(L),
            "p90_tokens": sorted(L)[int(0.9 * (len(L) - 1))],
            "hit_limit": sum(bool(rs[i].get("hit_limit")) for i in ids) / len(ids),
            "tagged_share": len(rt) / len(ids),
            "reasoning_tokens_mean": st.mean(rt) if rt else None,
            "acc_by_length_quartile": _quartile_acc(ids, lens[m], cor[m]),
            "acc_by_difficulty": {b: {"n": v["n"], "median_tokens": v["median_tokens"],
                                      "acc_short": sum(v["short"]) / len(v["short"]) if v["short"] else None,
                                      "acc_long": sum(v["long"]) / len(v["long"]) if v["long"] else None,
                                      "n_short": len(v["short"]), "n_long": len(v["long"])}
                                  for b, v in bins.items()},
        }
    # Relative length: each answer's tokens / that model's median on this benchmark. Raw lengths
    # mostly encode which model wrote the answer (GRPO is shorter than Instruct on GeoQA+, longer on
    # MathVista), so the raw test reduces to "which model is more accurate"; the relative test asks
    # whether the right answer was unusually short *for its model*.
    rel = {m: {i: v / (st.median(d.values()) or 1.0) for i, v in d.items()} for m, d in lens.items()}
    for a, b in PAIRS:
        if a in rows and b in rows:
            c = shorter_wins(rel[a], rel[b], cor[a], cor[b])
            c["p"] = mcnemar_exact(c["shorter_right"], c["longer_right"])
            raw = shorter_wins(lens[a], lens[b], cor[a], cor[b])
            c["raw"] = {**raw, "p": mcnemar_exact(raw["shorter_right"], raw["longer_right"])}
            out["sign_tests"][f"{a}|{b}"] = c
    return out


def _model_name(m: str) -> str:
    return MAIN_MODELS.get(m) or EXTRA_MODELS.get(m) or m


def write_audit_md(res: Dict[str, Dict], path: Path) -> None:
    L = ["# E4.5 Part A — length audit of existing outputs\n",
         "Greedy answers from the E4.2 / E4.3 evaluations (max 1,024 new tokens). GeoQA+ scored with the "
         "lenient rule for every model (identical to strict when a CONCLUSION block exists). Reasoning tokens "
         "are estimated as answer tokens × the REASONING block's share of characters (tagged answers only).\n"]
    for bench, r in res.items():
        L += [f"## {BENCH_NAMES[bench]}\n",
              "| Model | n | Accuracy | Mean tokens | Median | p90 | Hit limit | Tagged | Reasoning tokens (est.) "
              "| Acc. by length quartile (short → long) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for m, x in r["models"].items():
            q = " / ".join("–" if v is None else f"{100 * v:.0f}" for v in x["acc_by_length_quartile"])
            rt = "–" if x["reasoning_tokens_mean"] is None else f"{x['reasoning_tokens_mean']:.0f}"
            L.append(f"| {_model_name(m)} | {x['n']} | {_pct(x['acc'])} | {x['mean_tokens']:.0f} | "
                     f"{x['median_tokens']:.0f} | {x['p90_tokens']:.0f} | {_pct(x['hit_limit'])} | "
                     f"{_pct(x['tagged_share'])} | {rt} | {q} |")
        L += ["\n**Within difficulty bins** (hard = none of the other main models right on the item, easy = all of "
              "them, medium = some; short / long = at or below / above the model's median length in that bin):\n",
              "| Model | easy: short / long (n) | medium: short / long (n) | hard: short / long (n) |",
              "|---|---|---|---|"]
        for m, x in r["models"].items():
            cells = []
            for b in ("easy", "medium", "hard"):
                d = x["acc_by_difficulty"].get(b)
                cells.append("–" if not d else f"{_pct(d['acc_short'])} / {_pct(d['acc_long'])} ({d['n']})")
            L.append(f"| {_model_name(m)} | " + " | ".join(cells) + " |")
        if r["sign_tests"]:
            L += ["\n**Same item, different models** (items where exactly one model is right). *Relative* length = "
                  "tokens / the model's median on this benchmark, so the test asks whether the right answer was "
                  "unusually short for the model that wrote it. *Raw* length is shown for reference only: it mostly "
                  "says which model wrote the answer.\n",
                  "| Pair | right answer relatively shorter | relatively longer | sign test p | raw: shorter / longer, p |",
                  "|---|---:|---:|---:|---|"]
            for k, c in r["sign_tests"].items():
                a, b = k.split("|")
                rw = c.get("raw") or {}
                L.append(f"| {_model_name(a)} vs {_model_name(b)} | {c['shorter_right']} | {c['longer_right']} | "
                         f"{c['p']:.3f} | {rw.get('shorter_right', '–')} / {rw.get('longer_right', '–')}, "
                         f"{rw.get('p', float('nan')):.3f} |")
        L.append("")
    path.write_text("\n".join(L) + "\n")


def cmd_audit(cfg: Dict, tags: List[str]) -> None:
    eval_root = Path(cfg["output_root"]) / "e4_2" / "eval"
    out = Path(cfg["output_root"]) / "e4_5" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for bench in BENCHES:
        rows = {}
        for t in tags:
            f = eval_root / t / f"eval_{bench}.jsonl"
            if f.is_file():
                rows[t] = {r["id"]: r for r in _load_jsonl(f)}
            else:
                print(f"·  {t}/{bench}: not found — skipped")
        if not rows:
            continue
        common = set.intersection(*(set(r) for r in rows.values()))
        dropped = {t: len(r) - len(common) for t, r in rows.items() if len(r) != len(common)}
        if dropped:
            print(f"⚠  {bench}: restricted to the {len(common)} items every model has (dropped {dropped})")
        rows = {t: {i: r[i] for i in common} for t, r in rows.items()}
        res[bench] = audit_bench(bench, rows)
    (out / "audit.json").write_text(json.dumps(res, indent=2))
    write_audit_md(res, out / "audit.md")
    print((out / "audit.md").read_text())
    print(f"→ {out}")


# ── Part B: probe ─────────────────────────────────────────────────────────────

def _probe_dir(cfg: Dict, tag: str, limit: Optional[int]) -> Path:
    name = tag if not limit else f"{tag}_limit{limit}"
    return Path(cfg["output_root"]) / "e4_5" / "probe" / name


def build_probe_examples(cfg: Dict, tag: str, token_ends_fn, limit: Optional[int],
                         fractions=FRACTIONS) -> tuple:
    """Probe examples for every GeoQA+ test item of `tag` (test-file order), and skip counts."""
    img_root = Path(str(cfg["grpo"]["image_dir"])).expanduser()
    items = _load_jsonl(Path(str(cfg["grpo"]["test_file"])).expanduser())
    if limit:
        items = items[:limit]
    rows = {r["id"]: r for r in _load_jsonl(Path(cfg["output_root"]) / "e4_2" / "eval" / tag
                                            / "eval_geoqa_test.jsonl")}
    examples, skipped = [], {"no_answer_row": 0, "not_probeable": 0}
    for it in items:
        r = rows.get(it["id"])
        if r is None:
            skipped["no_answer_row"] += 1
            continue
        probes = make_probes(r["response"], token_ends_fn, fractions)
        if probes is None:
            skipped["not_probeable"] += 1
            continue
        orig = predicted_letter(r["response"], it["choices"])
        for p in probes:
            examples.append({
                "id": f"{it['id']}@{p['frac']:.2f}", "image": img_root / it["image"],
                "question": it["question"], "answer": it["gt"], "assistant_prefix": p["prefix"],
                "metadata": {"base_id": it["id"], "frac": p["frac"], "kept_tokens": p["kept_tokens"],
                             "n_reasoning_tokens": p["n_tokens"], "choices": it["choices"],
                             "image": it["image"], "orig_letter": orig,
                             "orig_correct": int(orig == it["gt"]),
                             "orig_n_new_tokens": r.get("n_new_tokens")}})
    return examples, skipped


def cmd_probe(cfg: Dict, tag: str, adapter: Optional[str], limit: Optional[int],
              batch_size: Optional[int], max_new_tokens: int) -> None:
    import E4_2_eval
    from common.batched_generate import generate_batched

    eval_meta = Path(cfg["output_root"]) / "e4_2" / "eval" / tag / "meta.json"
    if adapter is None:
        if not eval_meta.is_file():
            sys.exit(f"✗  {eval_meta} not found; pass --adapter")
        m = json.loads(eval_meta.read_text())
        if m.get("limit"):
            sys.exit(f"✗  tag {tag} is a limited eval run (limit {m['limit']}); probe a full run")
        adapter = m["adapter"]
    out = _probe_dir(cfg, tag, limit)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = {"tag": tag, "adapter": adapter, "limit": limit, "fractions": list(FRACTIONS),
            "max_new_tokens": max_new_tokens}
    if meta_path.is_file():
        prev = json.loads(meta_path.read_text())
        if {k: prev.get(k) for k in meta} != meta:
            sys.exit(f"✗  {out} holds a probe with different settings {prev}; remove it or change --limit")
    else:
        meta_path.write_text(json.dumps(meta, indent=2))

    model, processor = E4_2_eval.load_model(cfg, adapter)
    tok = processor.tokenizer

    def token_ends(text: str) -> List[int]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [e for _, e in enc["offset_mapping"]]

    examples, skipped = build_probe_examples(cfg, tag, token_ends, limit)
    print(f"[probe] {tag}: {len(examples)} probes ({len(examples) // len(FRACTIONS)} items × {len(FRACTIONS)} "
          f"fractions); skipped {skipped}")
    (out / "skipped.json").write_text(json.dumps(skipped, indent=2))

    def score(row: Dict) -> Dict:
        md = row["metadata"]
        row["forced_letter"] = predicted_letter(forced_text(row["response"]), md["choices"])
        row["correct"] = int(row["forced_letter"] == str(row["gt_answer"]).strip().upper())
        return row

    bs = batch_size or int((cfg.get("eval_e4_2", {}).get("geoqa_test") or {}).get("batch_size", 16))
    generate_batched(model, processor, examples, out / "probe_geoqa_test.jsonl", batch_size=bs,
                     max_new_tokens=max_new_tokens, max_pixels=cfg["model"].get("max_pixels"),
                     desc=f"probe {tag}", row_hook=score)
    probe_summary(cfg, tag, limit)


def probe_summary(cfg: Dict, tag: str, limit: Optional[int]) -> Dict:
    out = _probe_dir(cfg, tag, limit)
    rows = _load_jsonl(out / "probe_geoqa_test.jsonl")
    by_frac: Dict[float, List[dict]] = {}
    for r in rows:
        by_frac.setdefault(r["metadata"]["frac"], []).append(r)
    full = by_frac.get(1.0, [])
    agree = sum(r["forced_letter"] == r["metadata"]["orig_letter"] for r in full)
    n_items = len({r["metadata"]["base_id"] for r in rows})
    orig_acc = (sum(r["metadata"]["orig_correct"] for r in full) / len(full)) if full else None
    summ = {"tag": tag, "n_items": n_items, "orig_acc": orig_acc,
            "validity_agreement": agree / len(full) if full else None, "validity_n": len(full),
            "validity_pass": bool(full) and agree / len(full) >= 0.95, "fractions": {}}
    lines = [f"# E4.5 probe — {tag}" + (f" (first {limit} items)" if limit else ""),
             f"items {n_items}; original answers correct {_pct(orig_acc)}",
             f"validity: forced answer at f = 100% matches the original on {agree}/{len(full)} = "
             f"{_pct(summ['validity_agreement'])} (need ≥ 95%) → {'pass' if summ['validity_pass'] else 'FAIL'}",
             "", "| f | n | accuracy [95% CI] | no answer | mean kept reasoning tokens |", "|---:|---:|---|---:|---:|"]
    for f in sorted(by_frac):
        rs = by_frac[f]
        k = sum(r["correct"] for r in rs)
        lo, hi = wilson_ci(k, len(rs))
        na = sum(r["forced_letter"] is None for r in rs) / len(rs)
        kt = st.mean(r["metadata"]["kept_tokens"] for r in rs)
        summ["fractions"][str(f)] = {"n": len(rs), "acc": k / len(rs), "ci": [lo, hi], "no_answer": na,
                                     "kept_tokens_mean": kt}
        lines.append(f"| {f:.0%} | {len(rs)} | {_pct(k / len(rs))} [{_pct(lo)}, {_pct(hi)}] | {_pct(na)} | {kt:.0f} |")
    mism = [r for r in full if r["forced_letter"] != r["metadata"]["orig_letter"]][:5]
    if mism:
        lines += ["", "Examples where f = 100% differs from the original answer:"]
        lines += [f"- {r['metadata']['base_id'][:8]}: original {r['metadata']['orig_letter']}, forced "
                  f"{r['forced_letter']}, continuation {r['response'][:80]!r}" for r in mism]
    (out / "probe_summary.json").write_text(json.dumps(summ, indent=2))
    (out / "probe_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n→ {out}")
    return summ


def main() -> None:
    p = base_argparser("E4.5 — overthinking audit (put --set last: it takes all following KEY=VALUE words)")
    p.add_argument("cmd", choices=["audit", "probe", "probe-summary"])
    p.add_argument("--tags", nargs="+", default=list(MAIN_MODELS) + list(EXTRA_MODELS),
                   help="audit: eval tags under e4_2/eval")
    p.add_argument("--tag", default=None, help="probe: eval tag whose GeoQA+ answers are cut (sft, grpo_s42)")
    p.add_argument("--adapter", default=None, help="probe: override the adapter read from the tag's meta.json")
    p.add_argument("--limit", type=int, default=None, help="probe: first N test items (smoke test)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=32)
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])
    if args.cmd == "audit":
        cmd_audit(cfg, args.tags)
        return
    if not args.tag:
        p.error("--tag is required for probe / probe-summary")
    if args.cmd == "probe":
        cmd_probe(cfg, args.tag, args.adapter, args.limit, args.batch_size, args.max_new_tokens)
    else:
        probe_summary(cfg, args.tag, args.limit)


if __name__ == "__main__":
    main()
