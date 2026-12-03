#!/usr/bin/env python3
"""
E4_2_eval.py — Task 4 of E4.2: one evaluation harness for every model.

The SFT model and every GRPO checkpoint are evaluated with exactly this script,
so all E4.2 comparisons are paired: same items (seed-42 subsets), same prompt,
same batched greedy decoding, same batch composition (batches are formed from
the prompts only), same scorers.

Benchmarks
  geoqa_test   400 held-out GeoQA+ items (primary endpoint), scored with
               common/rewards.is_correct — the same rule as the RL reward. It is
               strict: the answer must be in a <CONCLUSION> block. scores.json
               also reports accuracy_lenient (common/rewards.is_correct_lenient:
               free-text answers allowed), used only to compare the Instruct
               model, which never writes a CONCLUSION block, with SFT and GRPO
  mathvista    MathVista testmini      (common/scoring_logic.score_mathvista)
  mmmu         MMMU validation subset  (score_mmmu)
  mathvision   MathVision test subset  (score_mathvision)
E4.6 transfer benchmarks (run only when named with --benchmarks):
  geometry3k   Geometry3K test, free-form numeric (score_geometry3k)
  chartqa      ChartQA test, human + machine questions (score_chartqa, relaxed accuracy)
  ai2d         AI2D test, science diagrams, multiple choice (score_ai2d)
  pope         POPE test, object hallucination yes/no (score_pope)

Outputs, in <output_root>/e4_2/eval/<tag>/:
  eval_<bench>.jsonl   one line per item: response, n_new_tokens, hit_limit,
                       tags_ok (all four LLaVA-CoT tags once, in order)
  scores.json          accuracy (Wilson 95% CI) and process metrics per benchmark
  meta.json            adapter, config, library versions, git commit
Re-running resumes: finished items are skipped. A tag is bound to one adapter;
re-using a tag with a different adapter is refused.

Usage:
    python E4_2_eval.py --adapter <path/to/adapter> --tag sft
    python E4_2_eval.py --adapter none --tag instruct            # no adapter (GeoQA+: see accuracy_lenient)
    python E4_2_eval.py --adapter <path> --tag sft_smoke --limit 20   # Task 4 acceptance
                                                   # (own tag: never mix limited and full runs)
    python E4_2_eval.py --tag sft --score-only                   # re-score, no GPU
    python E4_2_eval.py --adapter <path> --tag sft --benchmarks geometry3k,chartqa,ai2d,pope   # E4.6
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

from common.config import base_argparser, load_config
from common.rewards import format_ok, is_correct, is_correct_lenient, predicted_letter, predicted_letter_lenient
from common.scoring_logic import (extract_ai2d, extract_chartqa, extract_geometry3k, extract_yes_no, score_ai2d,
                                  score_chartqa, score_geometry3k, score_mathvision, score_mathvista, score_mmmu,
                                  score_pope, wilson_ci)

BENCHMARKS = ["geoqa_test", "mathvista", "mmmu", "mathvision"]          # default set (E4.2 – E4.5)
TRANSFER_BENCHMARKS = ["geometry3k", "chartqa", "ai2d", "pope"]          # E4.6, only when named


# ── Items ─────────────────────────────────────────────────────────────────────

def load_items(bench: str, cfg: Dict) -> List[Dict]:
    """Items in the common example format: id, image, question, answer, metadata."""
    from common import dataset_loaders as dl

    ecfg = cfg.get("eval_e4_2", {})
    bcfg = ecfg.get(bench) or {}
    # E4.6 benchmarks set their size under eval.<bench> only
    n = bcfg["max_samples"] if "max_samples" in bcfg else (cfg.get("eval", {}).get(bench) or {}).get("max_samples")
    seed = cfg["seed"]
    if bench == "geoqa_test":
        img_root = Path(str(cfg["grpo"]["image_dir"])).expanduser()
        items = []
        with open(Path(str(cfg["grpo"]["test_file"])).expanduser()) as fh:
            for line in fh:
                it = json.loads(line)
                items.append({"id": it["id"], "image": img_root / it["image"],
                              "question": it["question"], "answer": it["gt"],
                              "metadata": {"choices": it["choices"], "source": it["source"],
                                           "image": it["image"]}})
        return items[:n] if n else items
    e = cfg["eval"][bench]
    if bench == "mathvista":
        return dl.load_mathvista(e["dataset_id"], e["split"], n, seed)
    if bench == "mathvision":
        return dl.load_mathvision(e["dataset_id"], e["split"], n, seed)
    if bench == "mmmu":
        return dl.load_mmmu(e["dataset_id"], e["split"], n, seed, subjects=e.get("subjects"))
    loaders = {"geometry3k": dl.load_geometry3k, "chartqa": dl.load_chartqa,
               "ai2d": dl.load_ai2d, "pope": dl.load_pope}
    if bench in loaders:
        return loaders[bench](e["dataset_id"], e["split"], n, seed)
    raise ValueError(bench)


# ── Scoring ───────────────────────────────────────────────────────────────────

def _geoqa_score(row: Dict) -> bool:
    return is_correct(row["response"], row["gt_answer"], row["metadata"]["choices"])


SCORERS: Dict[str, Callable[[Dict], bool]] = {
    "geoqa_test": _geoqa_score,
    "mathvista": lambda r: score_mathvista(r["response"], r["gt_answer"], r.get("metadata") or {}),
    "mmmu": lambda r: score_mmmu(r["response"], r["gt_answer"], r.get("metadata") or {}),
    "mathvision": lambda r: score_mathvision(r["response"], r["gt_answer"], r.get("metadata") or {}),
    "geometry3k": lambda r: score_geometry3k(r["response"], r["gt_answer"], r.get("metadata") or {}),
    "chartqa": lambda r: score_chartqa(r["response"], r["gt_answer"], r.get("metadata") or {}),
    "ai2d": lambda r: score_ai2d(r["response"], r["gt_answer"], r.get("metadata") or {}),
    "pope": lambda r: score_pope(r["response"], r["gt_answer"], r.get("metadata") or {}),
}


def _answer_found(bench: str, row: Dict) -> bool:
    if bench == "geoqa_test":
        return predicted_letter(row["response"], row["metadata"]["choices"]) is not None
    if bench == "geometry3k":
        return extract_geometry3k(row["response"]) is not None
    if bench == "chartqa":
        return extract_chartqa(row["response"], row["gt_answer"]) is not None
    if bench == "ai2d":
        return extract_ai2d(row["response"], row.get("metadata") or {}) is not None
    if bench == "pope":
        return extract_yes_no(row["response"]) is not None
    from compare_runs import answer_extracted
    return answer_extracted(bench, row)


def _rate(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def score_bench(bench: str, path: Path) -> Dict:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    correct = [bool(SCORERS[bench](r)) for r in rows]
    n, k = len(rows), sum(correct)
    lo, hi = wilson_ci(k, n)
    out = {
        "n": n, "correct": k, "accuracy": k / n if n else float("nan"), "ci_95": [lo, hi],
        "mean_new_tokens": _rate(r.get("n_new_tokens", 0) for r in rows),
        "hit_limit_rate": _rate(bool(r.get("hit_limit")) for r in rows),
        "tags_ok_rate": _rate(bool(r.get("tags_ok", format_ok(r["response"]))) for r in rows),
        "no_answer_rate": _rate(not _answer_found(bench, r) for r in rows),
    }
    if bench == "geoqa_test":
        # Lenient scorer (free-text answers allowed) — for comparing with the
        # Instruct model only; "accuracy" above is the strict, pre-registered rule.
        lc = [is_correct_lenient(r["response"], r["gt_answer"], r["metadata"]["choices"]) for r in rows]
        kl = sum(lc)
        out.update({"accuracy_lenient": kl / n if n else float("nan"), "correct_lenient": kl,
                    "ci_95_lenient": list(wilson_ci(kl, n)),
                    "no_answer_rate_lenient": _rate(predicted_letter_lenient(r["response"], r["metadata"]["choices"])
                                                    is None for r in rows)})
    # accuracy by response-length quartile (early look at E4.5)
    lens = sorted(r.get("n_new_tokens", 0) for r in rows)
    if n >= 8:
        cuts = [lens[int(q * (n - 1))] for q in (0.25, 0.5, 0.75)]
        quart = [0, 0, 0, 0], [0, 0, 0, 0]
        for r, c in zip(rows, correct):
            qi = sum(r.get("n_new_tokens", 0) > x for x in cuts)
            quart[0][qi] += 1
            quart[1][qi] += c
        out["acc_by_length_quartile"] = [round(quart[1][i] / quart[0][i], 4) if quart[0][i] else None
                                         for i in range(4)]
        out["length_quartile_cuts"] = cuts
    if bench == "mathvista":
        by_task: Dict[str, List[bool]] = {}
        geo_src = []
        for r, c in zip(rows, correct):
            by_task.setdefault((r.get("metadata") or {}).get("task") or "unknown", []).append(c)
            if "geoqa" in str((r.get("metadata") or {}).get("source", "")).lower():
                geo_src.append(c)
        out["by_task"] = {t: {"n": len(v), "accuracy": sum(v) / len(v)} for t, v in sorted(by_task.items())}
        out["geoqa_sourced"] = {"n": len(geo_src), "accuracy": _rate(geo_src)}
    return out


def write_scores(out_dir: Path, benches: List[str]) -> Dict:
    scores = {}
    for b in benches:
        f = out_dir / f"eval_{b}.jsonl"
        if f.is_file():
            scores[b] = score_bench(b, f)
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2))
    print(f"\n── Scores ({out_dir.name}) " + "─" * 30)
    for b, s in scores.items():
        print(f"  {b:<11} {s['accuracy']:.3f} ({s['correct']}/{s['n']})  CI [{s['ci_95'][0]:.3f}, {s['ci_95'][1]:.3f}]"
              f" · tokens {s['mean_new_tokens']:.0f} · hit limit {s['hit_limit_rate']:.1%}"
              f" · tags ok {s['tags_ok_rate']:.1%} · no answer {s['no_answer_rate']:.1%}")
        if "accuracy_lenient" in s:
            print(f"  {'':<11} lenient (free-text answers allowed, for the Instruct comparison): "
                  f"{s['accuracy_lenient']:.3f} ({s['correct_lenient']}/{s['n']}) · "
                  f"no answer {s['no_answer_rate_lenient']:.1%}")
    return scores


# ── Model / provenance ────────────────────────────────────────────────────────

def load_model(cfg: Dict, adapter: str):
    import E4_1_sft_baseline as e41
    model, processor = e41.load_base_model(cfg)
    if adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        print(f"[eval] adapter loaded: {adapter}")
    else:
        print("[eval] no adapter — Instruct model")
    model.eval()
    return model, processor


def _provenance(cfg: Dict, adapter: str) -> Dict:
    meta = {"adapter": adapter, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(), "config": cfg}
    for pkg in ("torch", "transformers", "peft"):
        try:
            meta[pkg] = __import__(pkg).__version__
        except Exception:
            meta[pkg] = None
    try:
        meta["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                            text=True, check=True).stdout.strip()
    except Exception:
        meta["git_commit"] = None
    return meta


def main() -> None:
    p = base_argparser("E4.2 Task 4 — evaluation harness (put --set last)")
    p.add_argument("--adapter", default=None, help="LoRA adapter dir, or 'none' for the Instruct model")
    p.add_argument("--tag", required=True, help="output subdir name, e.g. sft, grpo_s42, grpo_s42_ckpt100")
    p.add_argument("--benchmarks", default=",".join(BENCHMARKS),
                   help=f"comma-separated subset of {BENCHMARKS}")
    p.add_argument("--limit", type=int, default=None, help="first N items per benchmark (smoke test)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="override for all benchmarks (default: eval_e4_2.<bench>.batch_size, "
                        "else eval_e4_2.batch_size)")
    p.add_argument("--score-only", action="store_true", help="re-score existing outputs, no generation")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    bad = [b for b in benches if b not in BENCHMARKS + TRANSFER_BENCHMARKS]
    if bad:
        p.error(f"unknown benchmark(s) {bad}; choose from {BENCHMARKS + TRANSFER_BENCHMARKS}")
    out_dir = Path(cfg["output_root"]) / "e4_2" / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        write_scores(out_dir, benches)
        return
    if not args.adapter:
        p.error("--adapter is required (a path, or 'none')")
    adapter = args.adapter if args.adapter.lower() == "none" else str(Path(args.adapter).expanduser())
    if adapter.lower() != "none" and not Path(adapter).is_dir():
        sys.exit(f"✗  adapter not found: {adapter}")

    # A tag is bound to one adapter and one --limit: batches are formed from the
    # items in the run, so mixing a limited and a full run would change batch
    # composition between models and break the paired comparison.
    meta_path = out_dir / "meta.json"
    if meta_path.is_file():
        prev = json.loads(meta_path.read_text())
        if prev.get("adapter") != adapter or prev.get("limit") != args.limit:
            sys.exit(f"✗  tag '{args.tag}' holds results for adapter {prev.get('adapter')!r} with "
                     f"limit {prev.get('limit')!r}; use a new --tag for adapter {adapter!r}, limit {args.limit!r}")
    else:
        meta_path.write_text(json.dumps({**_provenance(cfg, adapter), "limit": args.limit},
                                        indent=2, default=str))

    ecfg = cfg.get("eval_e4_2", {})
    batch = {b: int(args.batch_size or (ecfg.get(b) or {}).get("batch_size") or ecfg.get("batch_size", 16))
             for b in benches}
    print(f"[eval] tag {args.tag} · {out_dir} · benchmarks {benches} · batch {batch}"
          + (f" · limit {args.limit}" if args.limit else ""))

    from common.batched_generate import generate_batched
    model, processor = load_model(cfg, adapter)

    def add_tags(row: Dict) -> Dict:
        row["tags_ok"] = format_ok(row["response"])
        return row

    timing = {}
    for bench in benches:
        items = load_items(bench, cfg)
        if args.limit:
            items = items[: args.limit]
        stats = generate_batched(model, processor, items, out_dir / f"eval_{bench}.jsonl",
                                 batch_size=batch[bench], max_new_tokens=cfg["generation"]["max_new_tokens"],
                                 max_pixels=cfg["model"].get("max_pixels"), desc=bench,
                                 row_hook=add_tags)
        timing[bench] = stats
    (out_dir / f"timing_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(timing, indent=2))
    write_scores(out_dir, benches)


if __name__ == "__main__":
    main()
