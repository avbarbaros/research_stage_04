#!/usr/bin/env python3
"""
E4_2_build_splits.py — Task 1 of E4.2: held-out GeoQA+ splits for GRPO.

1. Rebuild the E4.1 SFT subset exactly: call load_sft_dataset() with the
   resolved E4.1 config, and independently replay its parse + seed-42 sample
   with row indices; both must agree id-for-id, and all 98,582 rows must parse
   (missing images would silently change the subset).
2. Held-out = parsed rows not in the SFT subset. Select the RL source
   (GeoQA+) by its image-path prefix, confirmed from a printed histogram.
3. Label each held-out GeoQA+ row from the first <CONCLUSION> of its reference
   trace (common/e4_2_data.py); drop rows that don't map to a choice letter.
4. Drop held-out rows whose image also appears in the SFT subset, group the
   rest by image, shuffle groups (seed 42), take 400 items as the test split
   and the remaining groups as the RL training split.
5. Reference-trace token lengths (p50/p95/p99) to set max_completion_length.

Outputs (in the directory of grpo.train_file — on Drive by default):
    sft_ids.json            ids + row indices of the 50k SFT subset
    geoqa_rl_train.jsonl    RL prompts
    geoqa_test.jsonl        primary-endpoint test items
    label_drops.jsonl       every dropped held-out row with its reason
    split_stats.json        counts, histogram, drop reasons, token lengths, checks

Splits are written only when every acceptance check passes.

Usage:
    python E4_2_build_splits.py
    python E4_2_build_splits.py --source-prefix geoqa+     # if auto-detect is ambiguous
"""

from __future__ import annotations

import collections
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from common.config import base_argparser, load_config
from common.dataset_loaders import _no_decode, _parse_sft_row, load_sft_dataset
from common.e4_2_data import (
    LETTERS,
    first_conclusion,
    image_prefix,
    label_from_conclusion,
    parse_choices,
)


def _replay_sft_subset(ds, max_samples, seed, img_root) -> tuple:
    """
    Re-run load_sft_dataset's scan + _select_subset, keeping row indices.
    Mirrors its scan_limit / early-stop rules exactly. random.sample picks
    positions from the population length only, so sampling range(n) with the
    same seed selects the same positions as sampling the example list.
    """
    parsed_idx: List[int] = []
    scan_limit = None if max_samples is None else max_samples * 10
    for i, row in enumerate(ds):
        if scan_limit and i >= scan_limit:
            break
        if _parse_sft_row(row, i, img_root) is not None:
            parsed_idx.append(i)
        if max_samples and len(parsed_idx) >= max_samples * 2:
            break
    if max_samples is None or max_samples >= len(parsed_idx):
        positions = list(range(len(parsed_idx)))
    else:
        positions = random.Random(seed).sample(range(len(parsed_idx)), max_samples)
    return parsed_idx, [parsed_idx[p] for p in positions]


def _percentiles(xs: List[int]) -> Dict[str, float]:
    if not xs:
        return {}
    s = sorted(xs)
    pick = lambda q: s[min(len(s) - 1, int(round(q * (len(s) - 1))))]
    return {"n": len(s), "mean": round(sum(s) / len(s), 1), "p50": pick(.5),
            "p90": pick(.9), "p95": pick(.95), "p99": pick(.99), "max": s[-1]}


def main() -> None:
    p = base_argparser("E4.2 Task 1 — build held-out GeoQA+ RL/test splits")
    p.add_argument("--source-prefix", default=None,
                   help="Image-path prefix of the RL source (default: the unique prefix containing 'geoqa')")
    p.add_argument("--expected-parsed", type=int, default=98582,
                   help="Rows E4.1 parsed (from its log); the rebuild must match it")
    p.add_argument("--n-audit", type=int, default=20, help="Random items printed for a human check")
    p.add_argument("--assume-images-present", action="store_true",
                   help="Skip the per-image file-existence check (no 170 GB image setup needed). "
                        "Valid because E4.1 parsed all 98,582 rows, i.e. no row was dropped for a "
                        "missing image; the parse count and id-equality checks still apply")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])
    t0 = time.time()

    # ── E4.1 settings ──────────────────────────────────────────────────────
    import yaml
    from datasets import load_dataset

    e41_dir = Path(str(cfg["grpo"]["sft_adapter"])).expanduser().parent
    resolved = e41_dir / "config_resolved.yaml"
    if not resolved.is_file():
        sys.exit(f"✗  {resolved} not found — needed to rebuild the E4.1 SFT subset exactly")
    rcfg = yaml.safe_load(resolved.read_text())
    dataset_id = rcfg["sft"]["dataset_id"]
    max_samples = rcfg["sft"].get("max_samples")
    seed = rcfg["seed"]
    img_dir = cfg["sft"].get("local_image_dir") or "/content/llava_cot_images"
    if args.assume_images_present:
        import common.dataset_loaders as dl
        _orig = dl._has_image
        # Path fields are image files under img_root; treat them as present
        dl._has_image = lambda f: True if isinstance(f, Path) else _orig(f)
        print("[splits] --assume-images-present: image files are NOT checked "
              "(justified only if E4.1 parsed every row — verified below)")
    elif not Path(img_dir).is_dir():
        sys.exit(f"✗  sft.local_image_dir={img_dir!r} not found — run `python setup.py` first, "
                 "or pass --assume-images-present")
    img_root = Path(img_dir)
    n_test = int(cfg.get("eval_e4_2", {}).get("geoqa_test", {}).get("max_samples", 400))
    out_dir = Path(str(cfg["grpo"]["train_file"])).expanduser().parent
    train_path = Path(str(cfg["grpo"]["train_file"])).expanduser()
    test_path = Path(str(cfg["grpo"]["test_file"])).expanduser()
    print(f"[splits] E4.1 run    : {e41_dir}")
    print(f"[splits] SFT subset  : {dataset_id}  max_samples={max_samples}  seed={seed}")
    print(f"[splits] images      : {img_root}")
    print(f"[splits] output dir  : {out_dir}")

    checks: Dict[str, Any] = {}

    # ── 1. SFT subset: official call + indexed replay ─────────────────────
    official = load_sft_dataset(dataset_id=dataset_id, max_samples=max_samples,
                                seed=seed, local_image_dir=str(img_root))
    official_ids = [ex["id"] for ex in official]
    del official

    ds = _no_decode(load_dataset(dataset_id, split="train"))
    parsed_idx, sft_idx = _replay_sft_subset(ds, max_samples, seed, img_root)
    col_id = [str(x) for x in ds["id"]]
    col_img = [str(x) for x in ds["image"]]
    replay_ids = [col_id[i] for i in sft_idx]

    checks["n_rows"] = len(ds)
    checks["n_parsed"] = len(parsed_idx)
    checks["parsed_matches_e4_1"] = len(parsed_idx) == args.expected_parsed
    checks["images_checked"] = not args.assume_images_present
    checks["n_sft"] = len(sft_idx)
    checks["sft_ids_match_load_sft_dataset"] = replay_ids == [str(x) for x in official_ids]
    checks["dataset_ids_unique"] = len(set(col_id)) == len(col_id)
    print(f"[splits] parsed {len(parsed_idx)} / {len(ds)} rows "
          f"(E4.1: {args.expected_parsed}) · SFT subset {len(sft_idx)} · "
          f"replay == load_sft_dataset: {checks['sft_ids_match_load_sft_dataset']}")

    sft_set = set(sft_idx)
    held_idx = [i for i in parsed_idx if i not in sft_set]
    sft_images = {col_img[i] for i in sft_idx}

    # ── 2. Source prefix ──────────────────────────────────────────────────
    hist_all = collections.Counter(image_prefix(x) for x in col_img)
    hist_held = collections.Counter(image_prefix(col_img[i]) for i in held_idx)
    print("[splits] image-path prefixes (all rows / held-out):")
    for pre, n in hist_all.most_common():
        print(f"           {pre:<16} {n:>6} / {hist_held.get(pre, 0):>6}")
    if args.source_prefix:
        prefix = args.source_prefix
        if prefix not in hist_all:
            sys.exit(f"✗  --source-prefix {prefix!r} is not one of the prefixes above")
    else:
        cands = [x for x in hist_all if "geoqa" in x.lower()]
        if len(cands) != 1:
            sys.exit(f"✗  could not pick the GeoQA+ prefix automatically (candidates: {cands}); "
                     "pass --source-prefix")
        prefix = cands[0]
    print(f"[splits] RL source prefix: {prefix!r}")

    # ── 3. Label held-out source rows ─────────────────────────────────────
    items, drops = [], []
    reasons = collections.Counter()
    for i in held_idx:
        if image_prefix(col_img[i]) != prefix:
            continue
        ex = _parse_sft_row(ds[i], i, img_root)
        reference = ex["answer"]
        choices = parse_choices(ex["question"])
        conclusion = first_conclusion(reference)
        gt, why = label_from_conclusion(conclusion, choices)
        reasons[why] += 1
        rec = {"id": col_id[i], "row_idx": i, "image": col_img[i], "question": ex["question"],
               "choices": choices, "source": prefix, "label_text": conclusion}
        if gt is None:
            drops.append({**rec, "reason": why})
            continue
        items.append({**rec, "gt": gt, "reference": reference})
    n_source_held = sum(reasons.values())
    parse_rate = reasons["ok"] / n_source_held if n_source_held else 0.0
    checks["label_parse_rate"] = round(parse_rate, 4)
    checks["label_parse_rate_ge_95"] = parse_rate >= 0.95
    print(f"[splits] held-out {prefix} rows: {n_source_held} · labelled {reasons['ok']} "
          f"({parse_rate:.1%}) · drops {dict((k, v) for k, v in reasons.items() if k != 'ok')}")

    # ── 4. Image-disjoint split ───────────────────────────────────────────
    kept = []
    for it in items:
        if it["image"] in sft_images:
            drops.append({k: it[k] for k in it if k != "reference"} | {"reason": "image_in_sft"})
        else:
            kept.append(it)
    n_img_drop = len(items) - len(kept)
    groups: Dict[str, List[dict]] = collections.defaultdict(list)
    for it in kept:
        groups[it["image"]].append(it)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    test, test_keys = [], set()
    for k in keys:
        if len(test) >= n_test:
            break
        test.extend(groups[k])
        test_keys.add(k)
    overflow = test[n_test:]
    test = test[:n_test]
    for it in overflow:   # same image as a test item → can't go to RL either
        drops.append({k: it[k] for k in it if k != "reference"} | {"reason": "test_group_overflow"})
    rl = [it for k in keys if k not in test_keys for it in groups[k]]
    print(f"[splits] dropped {n_img_drop} labelled rows whose image is in the SFT subset · "
          f"kept {len(kept)} rows on {len(groups)} images")
    print(f"[splits] test {len(test)} · RL train {len(rl)} · overflow dropped {len(overflow)}")

    # ── Acceptance: overlaps ──────────────────────────────────────────────
    sft_id_set = {col_id[i] for i in sft_idx}
    test_ids, rl_ids = {x["id"] for x in test}, {x["id"] for x in rl}
    test_imgs, rl_imgs = {x["image"] for x in test}, {x["image"] for x in rl}
    overlaps = {
        "id_sft_test": len(sft_id_set & test_ids), "id_sft_rl": len(sft_id_set & rl_ids),
        "id_rl_test": len(rl_ids & test_ids),
        "img_sft_test": len(sft_images & test_imgs), "img_sft_rl": len(sft_images & rl_imgs),
        "img_rl_test": len(rl_imgs & test_imgs),
    }
    checks["overlaps"] = overlaps
    checks["no_overlap"] = all(v == 0 for v in overlaps.values())
    checks["test_size_ok"] = len(test) == n_test
    print(f"[splits] overlaps (must all be 0): {overlaps}")

    # ── 5. Reference-trace token lengths ──────────────────────────────────
    lengths: Dict[str, Any] = {}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(rcfg["model"]["name"])
        for name, part in (("rl_train", rl), ("test", test)):
            lengths[name] = _percentiles([len(tok(x["reference"])["input_ids"]) for x in part])
        print(f"[splits] reference-trace tokens: {lengths}")
    except Exception as e:
        print(f"[splits] ⚠ token lengths skipped: {e}")

    gt_dist = {name: dict(sorted(collections.Counter(x["gt"] for x in part).items()))
               for name, part in (("rl_train", rl), ("test", test))}

    # ── Human check ───────────────────────────────────────────────────────
    print(f"\n[splits] {args.n_audit} random labelled items — check each label by eye:")
    rng = random.Random(0)
    for it in rng.sample(test + rl, min(args.n_audit, len(test) + len(rl))):
        q_stem = it["question"].split("\n")[0][:110]
        opt = it["choices"][LETTERS.index(it["gt"])]
        print(f"  · {it['id'][:8]} {it['image']}\n      Q: {q_stem}\n"
              f"      options: {it['choices']}\n"
              f"      CONCLUSION: {it['label_text'][:90]!r}  →  gt {it['gt']} ({opt})")

    # ── Write ─────────────────────────────────────────────────────────────
    required = ["parsed_matches_e4_1", "sft_ids_match_load_sft_dataset", "dataset_ids_unique",
                "label_parse_rate_ge_95", "no_overlap", "test_size_ok"]
    checks["all_passed"] = all(checks[k] for k in required) and checks["n_sft"] == max_samples
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "e4_1_run_dir": str(e41_dir), "dataset_id": dataset_id, "seed": seed,
        "source_prefix": prefix, "prefix_histogram_all": dict(hist_all),
        "prefix_histogram_held_out": dict(hist_held),
        "label_reasons": dict(reasons), "image_in_sft_dropped": n_img_drop,
        "test_overflow_dropped": len(overflow), "n_test": len(test), "n_rl_train": len(rl),
        "n_test_images": len(test_imgs), "n_rl_train_images": len(rl_imgs),
        "gt_letter_distribution": gt_dist, "reference_token_lengths": lengths,
        "checks": checks,
    }
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2))
    with open(out_dir / "label_drops.jsonl", "w") as fh:
        for d in drops:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    print("\n── Acceptance ──────────────────────────────────────────")
    for k in required + ["n_sft"]:
        v = checks[k]
        ok = v if isinstance(v, bool) else v == max_samples
        print(f"  {'✓' if ok else '✗'}  {k} = {v}")
    if not checks["all_passed"]:
        print(f"\n✗  Acceptance failed — splits NOT written. See {out_dir / 'split_stats.json'}")
        sys.exit(1)

    (out_dir / "sft_ids.json").write_text(json.dumps(
        {"dataset_id": dataset_id, "seed": seed, "max_samples": max_samples,
         "ids": replay_ids, "row_idx": sft_idx}, indent=0))
    for path, part in ((train_path, rl), (test_path, test)):
        with open(path, "w") as fh:
            for it in part:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"\n✓  Wrote {test_path.name} ({len(test)}), {train_path.name} ({len(rl)}), "
          f"sft_ids.json, label_drops.jsonl, split_stats.json → {out_dir}  "
          f"[{(time.time() - t0) / 60:.1f} min]")


if __name__ == "__main__":
    main()
