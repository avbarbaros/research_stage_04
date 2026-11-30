#!/usr/bin/env python3
"""
E4_2_grpo.py — Task 5 of E4.2: GRPO on top of the E4.1 SFT adapter (TRL).

Policy      Qwen2.5-VL-7B-Instruct + E4.1 adapter_final loaded with
            is_trainable=True, so step 0 is exactly the E4.1 model
            (checked: trainable parameters = adapter parameters, and greedy
            outputs on GeoQA+ test items reproduce the Task 4 SFT evaluation).
Algorithm   TRL GRPOTrainer, Dr. GRPO loss, no KL (beta 0), no std scaling;
            every GRPOConfig value comes from the `grpo:` block of config.yaml.
Data        geoqa_rl_train.jsonl (Task 1): conversational prompt + image column;
            gt / choices are passed through to the reward functions.
Rewards     common/rewards.accuracy_reward and format_reward, weights from config.
Logging     W&B (unless --no-wandb) and, locally, train_log.jsonl / train_log.csv
            per logged step with seconds per step and peak GPU memory, plus sample
            completions every save_steps in samples/step_<k>.jsonl.
Checkpoints <run_dir>/checkpoints/checkpoint-<k> every save_steps (on Drive when
            output_root is); --run-dir resumes from the latest one. The final
            adapter is saved as <run_dir>/adapter_final.

Usage:
    python E4_2_grpo.py --smoke                    # Task 5 acceptance: 5 steps, 8 prompts × 4
    python E4_2_grpo.py                            # full run (grpo.max_steps)
    python E4_2_grpo.py --run-dir <dir>            # resume
    (put --set last: it takes all following KEY=VALUE words)
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from common.config import base_argparser, load_config, save_resolved_config, set_seed
from common.rewards import (accuracy_reward, accuracy_reward_lenient, format_reward, predicted_letter,
                            predicted_letter_lenient)

NON_TRL_KEYS = {"sft_adapter", "train_file", "test_file", "image_dir"}
NULL_OK_IF_ABSENT = {"max_prompt_length"}       # see E4_2_preflight.py


# ── Data ──────────────────────────────────────────────────────────────────────

def build_dataset(cfg: Dict, limit: int | None = None):
    """TRL VLM format: conversational `prompt` (text only) + `image`; TRL inserts
    the image before the question, as in E4.1's prompt."""
    from datasets import Dataset, Image as HFImage

    img_root = Path(str(cfg["grpo"]["image_dir"])).expanduser()
    rows = []
    with open(Path(str(cfg["grpo"]["train_file"])).expanduser()) as fh:
        for line in fh:
            it = json.loads(line)
            rows.append({"id": it["id"], "prompt": [{"role": "user", "content": it["question"]}],
                         "image": str(img_root / it["image"]), "gt": it["gt"], "choices": it["choices"]})
    if limit:
        rows = rows[:limit]
    missing = [r["image"] for r in rows if not Path(r["image"]).is_file()]
    if missing:
        sys.exit(f"✗  {len(missing)} RL images missing under {img_root} (e.g. {missing[0]}) — "
                 "run `python setup.py --only-prefix geoqa+ --image-out-dir <grpo.image_dir>`")
    return Dataset.from_list(rows).cast_column("image", HFImage())


# ── Policy ────────────────────────────────────────────────────────────────────

def adapter_param_count(adapter: Path) -> int:
    from safetensors import safe_open
    n = 0
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt") as fh:
        for k in fh.keys():
            p = 1
            for d in fh.get_slice(k).get_shape():
                p *= d
            n += p
    return n


def load_policy(cfg: Dict, adapter: Path, init: str = "sft"):
    """
    Base model exactly as in E4.1 (dtype, attention, pixel limits) plus
      init="sft"      : the E4.1 adapter, trainable (E4.2 cold start)
      init="instruct" : a fresh LoRA with the E4.1 configuration (E4.3 RL-only);
                        LoRA B starts at 0, so step 0 is the Instruct model exactly
    """
    import E4_1_sft_baseline as e41
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    model, processor = e41.load_base_model(cfg)
    if init == "instruct":
        lc = cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc["lora_alpha"], lora_dropout=lc.get("lora_dropout", 0.0),
            target_modules=lc["target_modules"], bias=lc.get("bias", "none"), task_type=TaskType.CAUSAL_LM))
    else:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    return model, processor


def starting_policy_check(model, processor, cfg: Dict, ref_tag: str, lenient: bool = False) -> Dict:
    """
    Greedy-generate the GeoQA+ test items of the Task 4 reference run with the
    same batching (same items in the same order and batch size) and compare.
    Identical answers show the trainable policy at step 0 is the E4.1 model.
    """
    from common.batched_generate import generate_batched
    import E4_2_eval as ev

    ref_dir = Path(cfg["output_root"]) / "e4_2" / "eval" / ref_tag
    ref_file = ref_dir / "eval_geoqa_test.jsonl"
    if not ref_file.is_file():
        return {"ok": False, "reason": f"reference {ref_file} not found"}
    ref = {json.loads(l)["id"]: json.loads(l) for l in open(ref_file) if l.strip()}
    meta = json.loads((ref_dir / "meta.json").read_text()) if (ref_dir / "meta.json").is_file() else {}
    items = ev.load_items("geoqa_test", cfg)
    if meta.get("limit"):
        items = items[: meta["limit"]]
    items = [it for it in items if it["id"] in ref]
    bs = max(r.get("batch_size", 1) for r in ref.values())
    out = Path(cfg["_run_dir"]) / "start_check_geoqa.jsonl"
    out.unlink(missing_ok=True)
    generate_batched(model, processor, items, out, batch_size=bs,
                     max_new_tokens=cfg["generation"]["max_new_tokens"],
                     max_pixels=cfg["model"].get("max_pixels"), desc="start-check")
    now = {json.loads(l)["id"]: json.loads(l) for l in open(out) if l.strip()}
    letter = predicted_letter_lenient if lenient else predicted_letter   # Instruct answers have no CONCLUSION
    same_ans = sum(letter(now[i]["response"], ref[i]["metadata"]["choices"]) ==
                   letter(ref[i]["response"], ref[i]["metadata"]["choices"]) for i in now)
    same_txt = sum(now[i]["response"] == ref[i]["response"] for i in now)
    model.train()
    return {"ok": same_ans == len(now) and len(now) > 0, "n": len(now), "identical_answers": same_ans,
            "identical_text": same_txt, "reference": str(ref_file), "batch_size": bs}


# ── Rewards with provenance ───────────────────────────────────────────────────

def make_accuracy_reward(lenient: bool = False):
    """common.rewards.accuracy_reward (strict) or accuracy_reward_lenient (E4.3
    RL-only), plus the item id recorded with each completion (TRL's log_extra
    hook) so saved samples can be traced to their image. Logging can never
    change or break the reward."""
    base = accuracy_reward_lenient if lenient else accuracy_reward

    def accuracy_reward_logged(completions, gt, choices, id=None, log_extra=None, **kw):
        if log_extra is not None and id is not None:
            try:
                log_extra("id", list(id))
            except Exception:
                pass
        return base(completions, gt, choices, **kw)

    accuracy_reward_logged.__name__ = "accuracy_reward"     # keep TRL's metric names
    return accuracy_reward_logged


accuracy_reward_logged = make_accuracy_reward(lenient=False)


# ── Logging ───────────────────────────────────────────────────────────────────

def _text_only(messages: Any) -> str:
    """Prompt/completion messages → plain text (drops PIL images for JSON)."""
    if isinstance(messages, str):
        return messages
    out = []
    for m in messages or []:
        c = m.get("content", "") if isinstance(m, dict) else m
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out.extend(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return "\n".join(out)


def make_callback(run_dir: Path, sample_every: int, id_to_image: Dict[str, str]):
    import torch
    from transformers import TrainerCallback

    class E42Logger(TrainerCallback):
        """Per-step JSONL log with s/step and peak GPU memory; sample completions."""

        def __init__(self):
            self.trainer = None
            self.t_last, self.step_last = time.time(), None
            self.log_path = run_dir / "train_log.jsonl"
            (run_dir / "samples").mkdir(exist_ok=True)

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs or "loss" not in logs and "reward" not in logs:
                return
            now = time.time()
            step = state.global_step
            dt = (now - self.t_last) / max(1, step - (self.step_last if self.step_last is not None else step - 1))
            row = {"step": step, "time": round(now, 1), "sec_per_step": round(dt, 2)}
            if torch.cuda.is_available():
                row["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                torch.cuda.reset_peak_memory_stats()
            row.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            self.t_last, self.step_last = now, step

        def on_step_end(self, args, state, control, **kw):
            if self.trainer is None or state.global_step % sample_every:
                return
            L = self.trainer._logs
            n = len(L["completion"])
            ids = list(L.get("extra", {}).get("id", []))
            ids = [None] * (n - len(ids)) + ids if len(ids) < n else ids[-n:]
            rows = [{"step": state.global_step, "id": ids[i], "image": id_to_image.get(ids[i]),
                     "prompt": _text_only(L["prompt"][i]),
                     "completion": _text_only(L["completion"][i]),
                     "rewards": {k: v[i] for k, v in L["rewards"].items() if i < len(v)},
                     "advantage": L["advantages"][i] if i < len(L["advantages"]) else None}
                    for i in range(max(0, n - 8), n)]
            with open(run_dir / "samples" / f"step_{state.global_step}.jsonl", "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return E42Logger()


def jsonl_to_csv(jsonl: Path, csv_path: Path) -> None:
    if not jsonl.is_file():
        return
    rows = [json.loads(l) for l in open(jsonl) if l.strip()]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("step", "sec_per_step"), k))
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = base_argparser("E4.2 Task 5 — GRPO on the E4.1 SFT adapter (put --set last)")
    p.add_argument("--smoke", action="store_true", help="5 steps, 8 prompts, num_generations 4")
    p.add_argument("--run-dir", default=None, help="resume this run dir (latest checkpoint)")
    p.add_argument("--start-check-tag", default="sft_smoke",
                   help="Task 4 eval tag whose GeoQA+ outputs the step-0 policy must reproduce")
    p.add_argument("--skip-start-check", action="store_true")
    p.add_argument("--init", choices=["sft", "instruct"], default="sft",
                   help="starting policy: E4.1 adapter (E4.2) or a fresh LoRA on the Instruct model (E4.3)")
    p.add_argument("--reward", choices=["strict", "lenient"], default="strict",
                   help="accuracy reward: answer in CONCLUSION (E4.2) or also free-text answers (E4.3)")
    p.add_argument("--name", default=None, help="run-name prefix (default: e4_2_grpo / e4_3_rlonly)")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])

    import torch
    from trl import GRPOConfig, GRPOTrainer

    g = cfg["grpo"]
    seed = int(g.get("seed", cfg["seed"]))
    set_seed(seed)
    adapter = Path(str(g["sft_adapter"])).expanduser()
    prefix = args.name or ("e4_3_rlonly" if args.init == "instruct" else "e4_2_grpo")
    name = f"{prefix}{'_smoke' if args.smoke else ''}_s{seed}"
    run_dir = Path(args.run_dir) if args.run_dir else \
        Path(cfg["output_root"]) / ("e4_3" if args.init == "instruct" else "e4_2") / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["_run_dir"] = str(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    resuming = any(ckpt_dir.glob("checkpoint-*"))
    print(f"[grpo] run dir {run_dir}{' (resuming)' if resuming else ''} · init {args.init} · "
          f"reward {args.reward} · " + (f"adapter {adapter}" if args.init == "sft" else "fresh LoRA"))

    # ── GRPOConfig from config.yaml (validated against the installed TRL) ──
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    trl_kwargs = {}
    for k, v in g.items():
        if k in NON_TRL_KEYS:
            continue
        if k not in fields:
            if k in NULL_OK_IF_ABSENT and v is None:
                continue
            sys.exit(f"✗  GRPOConfig has no field '{k}' — run E4_2_preflight.py")
        trl_kwargs[k] = v
    if args.smoke:
        trl_kwargs.update(max_steps=5, num_generations=4, save_steps=5, logging_steps=1)
    trl_kwargs.update(
        output_dir=str(ckpt_dir), bf16=torch.cuda.is_available(), gradient_checkpointing=True,
        report_to=[] if args.no_wandb else ["wandb"], run_name=name, save_total_limit=None,
        generation_kwargs={"use_cache": True},
    )
    if "num_completions_to_print" in fields:
        trl_kwargs["num_completions_to_print"] = 2
    if not args.no_wandb:
        os.environ.setdefault("WANDB_PROJECT", cfg.get("wandb", {}).get("project", "research_stage_04"))
    gcfg = GRPOConfig(**trl_kwargs)
    save_resolved_config({**cfg, "_trl": {k: str(v) for k, v in trl_kwargs.items()},
                          "_init": args.init, "_reward": args.reward}, run_dir,
                         f"config_resolved_{time.strftime('%Y%m%d_%H%M%S')}.yaml")
    print(f"[grpo] {gcfg.per_device_train_batch_size} × {gcfg.gradient_accumulation_steps} = "
          f"{gcfg.per_device_train_batch_size * gcfg.gradient_accumulation_steps} completions "
          f"= {gcfg.per_device_train_batch_size * gcfg.gradient_accumulation_steps // gcfg.num_generations} "
          f"prompts × {gcfg.num_generations} per step · loss {gcfg.loss_type} · beta {gcfg.beta} · "
          f"scale_rewards {gcfg.scale_rewards} · max_steps {gcfg.max_steps}")

    # ── Policy ──
    model, processor = load_policy(cfg, adapter, init=args.init)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_adapter = adapter_param_count(adapter)
    print(f"[grpo] trainable parameters {n_train:,} · E4.1 adapter file {n_adapter:,}")
    if n_train != n_adapter:
        sys.exit("✗  trainable parameters ≠ E4.1 adapter parameters — "
                 + ("the policy is not the E4.1 adapter" if args.init == "sft"
                    else "the fresh LoRA does not match the E4.1 LoRA configuration"))

    checks: Dict[str, Any] = {"trainable_params": n_train, "trainable_matches_adapter": True,
                              "init": args.init, "reward": args.reward}
    if not resuming and not args.skip_start_check:
        sc = starting_policy_check(model, processor, cfg, args.start_check_tag, lenient=args.reward == "lenient")
        checks["start_policy"] = sc
        print(f"[grpo] step-0 policy vs Task 4 '{args.start_check_tag}': "
              f"{sc.get('identical_answers')}/{sc.get('n')} identical answers, "
              f"{sc.get('identical_text')}/{sc.get('n')} identical text — {'✓' if sc['ok'] else '✗'}"
              + (f" ({sc['reason']})" if sc.get("reason") else ""))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    # ── Train ──
    dataset = build_dataset(cfg, limit=8 if args.smoke else None)
    print(f"[grpo] RL prompts: {len(dataset)}")
    with open(Path(str(g["train_file"])).expanduser()) as fh:
        id_to_image = {it["id"]: it["image"] for it in map(json.loads, fh)}
    logger_cb = make_callback(run_dir, sample_every=1 if args.smoke else int(gcfg.save_steps),
                              id_to_image=id_to_image)
    trainer = GRPOTrainer(model=model, reward_funcs=[make_accuracy_reward(args.reward == "lenient"), format_reward], args=gcfg,
                          train_dataset=dataset, processing_class=processor, callbacks=[logger_cb])
    logger_cb.trainer = trainer
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resuming else None)
    train_min = (time.time() - t0) / 60

    final = run_dir / "adapter_final"
    trainer.model.save_pretrained(str(final))
    processor.save_pretrained(str(final))
    jsonl_to_csv(run_dir / "train_log.jsonl", run_dir / "train_log.csv")
    print(f"[grpo] adapter saved → {final}  ({train_min:.1f} min)")

    # ── Acceptance (smoke) ──
    log = [json.loads(l) for l in open(run_dir / "train_log.jsonl")] if (run_dir / "train_log.jsonl").is_file() else []
    rewards = [r["reward"] for r in log if r.get("reward") is not None]
    peak = max((r.get("peak_gpu_gb", 0) for r in log), default=0)
    n_saved = adapter_param_count(final)
    checks.update({
        "steps_logged": len(log), "reward_mean_per_step": rewards,
        "rewards_nonzero": any(r > 0 for r in rewards),
        "rewards_vary": len(set(round(r, 4) for r in rewards)) > 1
                        or any(r.get("reward_std", 0) > 0 for r in log),
        # loss ≈ 0 is expected (on-policy ratio 1, group-centred advantages); the
        # gradient is what must be non-zero. All-truncated batches are masked out
        # (mask_truncated_completions) and give zero gradient.
        "grad_flows": any((r.get("grad_norm") or 0) > 0 for r in log),
        "clipped_ratio_per_step": [r.get("completions/clipped_ratio") for r in log],
        "zero_std_group_share_per_step": [r.get("frac_reward_zero_std") for r in log],
        "peak_gpu_gb": peak, "peak_below_21gb": peak < 21,
        "saved_adapter_params": n_saved, "saved_adapter_reloads": n_saved == n_adapter,
        "sec_per_step_median": sorted(r["sec_per_step"] for r in log)[len(log) // 2] if log else None,
        "train_minutes": round(train_min, 1),
    })
    (run_dir / "acceptance.json").write_text(json.dumps(checks, indent=2, default=str))
    print("\n── Acceptance " + ("(smoke) " if args.smoke else "") + "─" * 40)
    for k in ("trainable_matches_adapter", "rewards_nonzero", "rewards_vary", "grad_flows",
              "peak_below_21gb", "saved_adapter_reloads"):
        print(f"  {'✓' if checks[k] else '✗'}  {k}")
    if "start_policy" in checks:
        print(f"  {'✓' if checks['start_policy']['ok'] else '✗'}  start_policy_matches_sft")
    print(f"     reward per step {[round(r, 3) for r in rewards]} · peak GPU {peak} GB · "
          f"median {checks['sec_per_step_median']} s/step")
    print(f"     truncated share per step {checks['clipped_ratio_per_step']} · "
          f"zero-variance groups per step {checks['zero_std_group_share_per_step']}")


if __name__ == "__main__":
    main()
