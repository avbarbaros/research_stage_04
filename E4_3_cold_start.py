#!/usr/bin/env python3
"""
E4_3_cold_start.py — E4.3 RL-only run: GRPO from the Instruct model, no SFT.

Runs the E4.2 training code (E4_2_grpo.py) with
    --init instruct        fresh LoRA (E4.1 configuration) on the Instruct model
    --reward lenient       accuracy read from free text when there is no CONCLUSION
    --start-check-tag instruct_smoke   step-0 policy must reproduce the Instruct model
Everything else (prompts, order, group size, LR, steps, seed, loss) comes from
the same `grpo:` block of config.yaml as the E4.2 cold-start run. Design and the
pre-registered decision rule: docs/E4_3_PLAN.md.

Usage (put --set last):
    python E4_2_eval.py --adapter none --tag instruct_smoke --benchmarks geoqa_test --limit 20 --set output_root=$OUT
    python E4_3_cold_start.py --smoke --set output_root=$OUT
    python E4_3_cold_start.py --run-dir $OUT/e4_3/e4_3_rlonly_s42 --set output_root=$OUT
"""

from __future__ import annotations

import sys

import E4_2_grpo

DEFAULTS = {"--init": "instruct", "--reward": "lenient", "--start-check-tag": "instruct_smoke"}


def main() -> None:
    argv = sys.argv[1:]
    cut = argv.index("--set") if "--set" in argv else len(argv)     # --set takes all following words
    head, tail = argv[:cut], argv[cut:]
    for flag, value in DEFAULTS.items():
        if flag not in head:
            head += [flag, value]
    if head[head.index("--init") + 1] != "instruct":
        sys.exit("✗  E4.3 is the RL-only run: --init must be instruct (use E4_2_grpo.py for the cold start)")
    sys.argv = [sys.argv[0]] + head + tail
    E4_2_grpo.main()


if __name__ == "__main__":
    main()
