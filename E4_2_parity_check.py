#!/usr/bin/env python3
"""
E4_2_parity_check.py — Task 3 acceptance: batched generation vs the E4.1 path.

Loads the SFT model (base + E4.1 adapter_final) once and answers the same
100 MathVista testmini items twice:
  • batch-1 : E4.1's own run_inference (imported, unchanged)
  • batched : common/batched_generate.generate_batched (left padding, batch B)
then compares the extracted answers and accuracies.

Accept: ≥ 95% identical extracted answers and accuracy within 1 pt.
Greedy decoding is deterministic per input, but padding changes the bf16
arithmetic slightly, so a few long generations can diverge; that is what the
95% threshold allows for.

Also reports agreement with the original E4.1 eval_mathvista.jsonl (same
adapter, produced right after training) for information only.

Usage:
    python E4_2_parity_check.py                       # both paths, 100 items
    python E4_2_parity_check.py --batch-size 8        # if 16 runs out of memory
    python E4_2_parity_check.py --run-dir <dir>       # resume an interrupted check
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

from common.batched_generate import generate_batched
from common.config import base_argparser, load_config
from common.dataset_loaders import load_mathvista
from common.scoring_logic import (
    _answer_region,
    _extract_boxed,
    _extract_choice_letter,
    _extract_last_number,
    score_mathvista,
)


def extracted_answer(row: Dict) -> Optional[str]:
    """What the MathVista scorer reads from a response (letter or number)."""
    meta = row.get("metadata") or {}
    region = _answer_region(row.get("response") or "")
    if meta.get("question_type") == "multi_choice":
        return _extract_choice_letter(region, meta.get("choices"))
    return _extract_boxed(region) or _extract_last_number(region)


def load_rows(path: Path) -> Dict[str, Dict]:
    rows = {}
    if path.is_file():
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows[str(r["id"])] = r
    return rows


def compare(a: Dict[str, Dict], b: Dict[str, Dict], ids) -> Dict:
    ids = [i for i in ids if i in a and i in b]
    same_ans = [extracted_answer(a[i]) == extracted_answer(b[i]) for i in ids]
    same_txt = [a[i]["response"] == b[i]["response"] for i in ids]
    acc = lambda rows: sum(score_mathvista(rows[i]["response"], rows[i]["gt_answer"],
                                           rows[i].get("metadata") or {}) for i in ids) / max(len(ids), 1)
    return {"n": len(ids), "identical_extracted": sum(same_ans) / max(len(ids), 1),
            "identical_response": sum(same_txt) / max(len(ids), 1),
            "acc_a": acc(a), "acc_b": acc(b),
            "diverging": [i for i, s in zip(ids, same_ans) if not s]}


def _prefix_len(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _quantiles(xs, qs=(0.1, 0.25, 0.5, 0.75)):
    s = sorted(xs)
    return {f"p{int(q * 100)}": s[min(len(s) - 1, int(q * (len(s) - 1)))] for q in qs} if s else {}


def diagnose(run_dir: Path, items, ids, adapter: Path, cfg: Dict, n_bs1: int, gpu: bool) -> None:
    """
    Explain a parity failure: bug (inputs differ) or numerics (batch shape)?
      1. batch-1 rerun vs original E4.1 JSONL: is batch-1 decoding reproducible?
      2. where do batched and batch-1 responses first differ? A bug shows up
         at the very start (different inputs); bf16 drift after a shared prefix.
      3. (GPU) generate_batched at batch size 1 — no padding, same inputs as
         E4.1 — must reproduce batch-1 exactly if the prompt code is right.
    """
    b1 = load_rows(run_dir / "eval_mathvista_batch1.jsonl")
    bb = load_rows(run_dir / "eval_mathvista_batched.jsonl")
    e41 = load_rows(adapter.parent / "eval_mathvista.jsonl")
    report: Dict = {}

    print("\n── 1. Is batch-1 decoding reproducible? ─────────────────")
    if e41:
        same = [b1[i]["response"] == e41[i]["response"] for i in ids if i in b1 and i in e41]
        report["batch1_rerun_vs_e4_1_identical_text"] = sum(same) / max(len(same), 1)
        print(f"  batch-1 rerun vs original E4.1 output: identical text {sum(same)}/{len(same)}")

    print("\n── 2. Where do batched and batch-1 responses first differ? ─")
    rows = []
    for i in ids:
        if i in b1 and i in bb:
            a, b = b1[i]["response"], bb[i]["response"]
            if a != b:
                k = _prefix_len(a, b)
                rows.append((k, k / max(len(a), 1), i))
    early = [i for k, _, i in rows if k < 20]
    report["n_text_differs"] = len(rows)
    report["shared_prefix_chars"] = _quantiles([k for k, _, _ in rows])
    report["shared_prefix_fraction"] = {q: round(v, 2) for q, v in _quantiles([f for _, f, _ in rows]).items()}
    report["differ_within_first_20_chars"] = early
    print(f"  responses that differ: {len(rows)}/{len(ids)}")
    print(f"  shared prefix before first difference (chars): {report['shared_prefix_chars']}")
    print(f"  ... as a fraction of the batch-1 response:     {report['shared_prefix_fraction']}")
    print(f"  differ within the first 20 characters: {len(early)}  {early[:10]}")
    for i in early[:3]:
        print(f"    {i}: batch-1 {b1[i]['response'][:70]!r}\n    {' ' * len(i)}  batched {bb[i]['response'][:70]!r}")

    if gpu:
        print(f"\n── 3. generate_batched at batch size 1 ({n_bs1} items) ──────────")
        import E4_1_sft_baseline as e41m
        from peft import PeftModel
        model, processor = e41m.load_base_model(cfg)
        model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        sub = [ex for ex in items if ex["id"] in set(ids[:n_bs1])]
        out = run_dir / "eval_mathvista_batched_bs1.jsonl"
        generate_batched(model, processor, sub, out, batch_size=1,
                         max_new_tokens=cfg["generation"]["max_new_tokens"],
                         max_pixels=cfg["model"].get("max_pixels"), desc="bs1")
        bs1 = load_rows(out)
        same = [bs1[i]["response"] == b1[i]["response"] for i in bs1 if i in b1]
        report["batched_code_bs1_vs_batch1_identical_text"] = sum(same) / max(len(same), 1)
        print(f"  batched code at batch 1 vs E4.1 batch-1: identical text {sum(same)}/{len(same)}")

    (run_dir / "parity_diagnosis.json").write_text(json.dumps(report, indent=2))
    print(f"\n→ {run_dir / 'parity_diagnosis.json'}")


def shape_test(run_dir: Path, items, adapter: Path, cfg: Dict, test_ids, bs: int) -> None:
    """
    Separate batch-shape numerics from padding: put bs copies of ONE item in a
    batch, so nothing is padded and only the batch size differs from batch-1.
      copies identical to each other but ≠ batch-1 → batch shape alone changes
        the bf16 arithmetic (numerical drift, no padding involved)
      copies == batch-1 → divergence needs padding; inspect padding handling
    """
    import E4_1_sft_baseline as e41m
    from peft import PeftModel
    b1 = load_rows(run_dir / "eval_mathvista_batch1.jsonl")
    model, processor = e41m.load_base_model(cfg)
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    by_id = {ex["id"]: ex for ex in items}
    report = {}
    print(f"\n── Shape test: {bs} copies of one item per batch (no padding) ──")
    for tid in test_ids:
        ex = by_id[tid]
        out = run_dir / f"shape_test_{tid}.jsonl"
        out.unlink(missing_ok=True)
        copies = [{**ex, "id": f"{tid}#{k}"} for k in range(bs)]
        generate_batched(model, processor, copies, out, batch_size=bs,
                         max_new_tokens=cfg["generation"]["max_new_tokens"],
                         max_pixels=cfg["model"].get("max_pixels"), desc=f"shape {tid}")
        rows = load_rows(out)
        texts = [rows[f"{tid}#{k}"]["response"] for k in range(bs)]
        ref = b1[tid]["response"]
        r = {"copies_all_identical": len(set(texts)) == 1,
             "copies_equal_batch1": sum(t == ref for t in texts),
             "shared_prefix_with_batch1": _prefix_len(texts[0], ref)}
        report[tid] = r
        print(f"  {tid}: copies identical to each other: {r['copies_all_identical']} · "
              f"equal to batch-1: {r['copies_equal_batch1']}/{bs} · "
              f"shared prefix with batch-1: {r['shared_prefix_with_batch1']} chars")
        print(f"      batch-1 : {ref[:70]!r}\n      batch-{bs}: {texts[0][:70]!r}")
    drift = all(not v["copies_equal_batch1"] for v in report.values())
    print("\n  → " + ("batch shape alone changes the output: numerical drift, padding not needed"
                     if drift else "some copies match batch-1: padding contributes — inspect further"))
    (run_dir / "parity_shape_test.json").write_text(json.dumps(report, indent=2))


def main() -> None:
    p = base_argparser("E4.2 Task 3 — batched-generation parity check (put --set last)")
    p.add_argument("--n", type=int, default=100, help="MathVista items to compare")
    p.add_argument("--seed", type=int, default=0, help="seed for picking the items")
    p.add_argument("--batch-size", type=int, default=None, help="default: eval_e4_2.batch_size")
    p.add_argument("--adapter", default=None, help="default: grpo.sft_adapter")
    p.add_argument("--run-dir", default=None, help="resume this parity run dir")
    p.add_argument("--diagnose", action="store_true",
                   help="explain a parity failure (needs --run-dir of a finished check)")
    p.add_argument("--diag-n", type=int, default=20,
                   help="--diagnose: items to regenerate with the batched code at batch size 1")
    p.add_argument("--shape-test", nargs="*", default=None, metavar="ID",
                   help="batch of identical copies of these items (default: the first 3 items "
                        "that diverged early in parity_diagnosis.json); needs --run-dir")
    p.add_argument("--no-gpu", action="store_true",
                   help="--diagnose: only analyse existing outputs, skip the batch-size-1 run")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])

    import torch
    from peft import PeftModel
    import E4_1_sft_baseline as e41

    bs = args.batch_size or int(cfg.get("eval_e4_2", {}).get("batch_size", 16))
    adapter = Path(args.adapter or cfg["grpo"]["sft_adapter"]).expanduser()
    run_dir = Path(args.run_dir) if args.run_dir else \
        Path(cfg["output_root"]) / "e4_2" / f"parity_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    timing_file = run_dir / "timing.json"
    timing = json.loads(timing_file.read_text()) if timing_file.is_file() else {}
    print(f"[parity] run dir {run_dir} · adapter {adapter} · batch {bs}")

    mv = cfg["eval"]["mathvista"]
    pool = load_mathvista(mv["dataset_id"], mv["split"], None, cfg["seed"])
    items = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    ids = [ex["id"] for ex in items]

    if args.shape_test is not None:
        if not args.run_dir:
            p.error("--shape-test needs --run-dir of a diagnosed parity check")
        tids = args.shape_test or json.loads(
            (run_dir / "parity_diagnosis.json").read_text())["differ_within_first_20_chars"][:3]
        shape_test(run_dir, items, adapter, cfg, tids, bs)
        return

    if args.diagnose:
        if not args.run_dir:
            p.error("--diagnose needs --run-dir of a finished parity check")
        diagnose(run_dir, items, ids, adapter, cfg, args.diag_n, gpu=not args.no_gpu)
        return

    model, processor = e41.load_base_model(cfg)
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    # Batched first: its speed is the number we are waiting for
    stats = generate_batched(model, processor, items, run_dir / "eval_mathvista_batched.jsonl",
                             batch_size=bs, max_new_tokens=cfg["generation"]["max_new_tokens"],
                             max_pixels=cfg["model"].get("max_pixels"), desc="batched")
    if stats["items"]:
        timing["batched"] = stats
        timing["batched"]["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1) \
            if torch.cuda.is_available() else None
        timing_file.write_text(json.dumps(timing, indent=2))

    t0 = time.time()
    n_before = len(load_rows(run_dir / "eval_mathvista_batch1.jsonl"))
    e41.run_inference(model, processor, "mathvista_batch1", items, cfg, run_dir)
    n_new = len(load_rows(run_dir / "eval_mathvista_batch1.jsonl")) - n_before
    if n_new:
        el = time.time() - t0
        timing["batch1"] = {"items": n_new, "seconds": el, "items_per_min": n_new / el * 60}
        timing_file.write_text(json.dumps(timing, indent=2))

    batched = load_rows(run_dir / "eval_mathvista_batched.jsonl")
    batch1 = load_rows(run_dir / "eval_mathvista_batch1.jsonl")
    c = compare(batch1, batched, ids)
    e41_rows = load_rows(adapter.parent / "eval_mathvista.jsonl")
    c_e41 = compare(e41_rows, batched, ids) if e41_rows else None

    print("\n── Parity: batched vs E4.1 batch-1 path ─────────────────")
    print(f"  items compared       : {c['n']}")
    print(f"  identical extracted  : {c['identical_extracted']:.1%}   (accept ≥ 95%)")
    print(f"  identical full text  : {c['identical_response']:.1%}")
    print(f"  accuracy batch-1     : {c['acc_a']:.3f}")
    print(f"  accuracy batched     : {c['acc_b']:.3f}   (|Δ| = {abs(c['acc_a'] - c['acc_b']) * 100:.1f} pt, accept ≤ 1 pt)")
    for k in ("batch1", "batched"):
        if k in timing:
            print(f"  speed {k:<8}       : {timing[k]['items_per_min']:.1f} items/min")
    if "batch1" in timing and "batched" in timing:
        print(f"  speed-up             : {timing['batched']['items_per_min'] / timing['batch1']['items_per_min']:.1f}×")
    if timing.get("batched", {}).get("peak_gpu_gb"):
        print(f"  peak GPU (batched)   : {timing['batched']['peak_gpu_gb']} GB")
    hit = sum(r.get("hit_limit", False) for r in batched.values())
    print(f"  batched hit 1024-token limit: {hit}/{len(batched)}")
    if c_e41:
        print(f"  (info) vs original E4.1 JSONL: identical extracted {c_e41['identical_extracted']:.1%}, "
              f"acc {c_e41['acc_a']:.3f} vs {c_e41['acc_b']:.3f}")
    for i in c["diverging"][:5]:
        print(f"    diverges {i}: batch-1 {extracted_answer(batch1[i])!r} vs batched {extracted_answer(batched[i])!r}")

    ok = (c["n"] == len(ids) and c["identical_extracted"] >= 0.95
          and abs(c["acc_a"] - c["acc_b"]) <= 0.01 + 1e-9)
    (run_dir / "parity_report.json").write_text(json.dumps(
        {"batch_size": bs, "ids": ids, "vs_batch1": c, "vs_e4_1_jsonl": c_e41,
         "timing": timing, "passed": ok}, indent=2))
    print(f"\n{'✓  Parity check passed' if ok else '✗  Parity check FAILED'} → {run_dir / 'parity_report.json'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
