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


def main() -> None:
    p = base_argparser("E4.2 Task 3 — batched-generation parity check (put --set last)")
    p.add_argument("--n", type=int, default=100, help="MathVista items to compare")
    p.add_argument("--seed", type=int, default=0, help="seed for picking the items")
    p.add_argument("--batch-size", type=int, default=None, help="default: eval_e4_2.batch_size")
    p.add_argument("--adapter", default=None, help="default: grpo.sft_adapter")
    p.add_argument("--run-dir", default=None, help="resume this parity run dir")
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
