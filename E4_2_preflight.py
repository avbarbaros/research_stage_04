#!/usr/bin/env python3
"""
E4_2_preflight.py — Task 0 of E4.2 (GRPO on the E4.1 SFT checkpoint).

Read-only checks that everything E4.2 depends on is in place, before any
split building or training. Nothing under the E4.1 run directory is written.

Checks
  1. Environment   : Python, torch, transformers, trl, peft, accelerate,
                     datasets versions; GPU name and memory
  2. E4.1 adapter  : adapter_final exists, matches config.yaml (base model,
                     r, alpha, target modules) and has 47,589,376 parameters
  3. E4.1 evals    : eval_*.jsonl present and complete (unique ids vs expected)
  4. TRL GRPO      : every key of the `grpo:` block in config.yaml is a
                     GRPOConfig field; GRPOConfig(**grpo) constructs; dr_grpo
                     is implemented; how reward scaling is expressed; extra
                     fields the plan relies on exist; GRPOTrainer takes PEFT
  5. Task-1 inputs : LLaVA-CoT images present (Task 1 must re-parse all
                     98,582 rows exactly as E4.1 did, or the SFT ids differ)
  6. Output root   : <output_root>/e4_2 is writable; git commit recorded

Exit code 0 when every required check passes, 1 otherwise; each failure
names exactly what is missing.

Usage:
    python E4_2_preflight.py
    python E4_2_preflight.py --set output_root=/content/drive/MyDrive/MMRM/research_stage_04/outputs
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from common.config import base_argparser, load_config

# Keys of the `grpo:` block that are ours, not GRPOConfig arguments
NON_TRL_KEYS = {"sft_adapter", "train_file", "test_file", "image_dir"}
# Keys whose null value means "feature off": if the installed GRPOConfig has
# no such field, the feature cannot be on, so a null value passes and the key
# is dropped. (Newer TRL removed max_prompt_length and never truncates prompts;
# older TRL has it with default 512, which would cut image tokens, so there it
# must be passed explicitly as None.)
NULL_OK_IF_ABSENT = {"max_prompt_length"}
# GRPOConfig fields the plan relies on beyond what config.yaml sets today
PLAN_EXTRA_FIELDS = ["steps_per_generation"]
EXPECTED_TRAINABLE = 47_589_376          # E4.1 LoRA (r=16, all projections)
E41_BENCHES = ["mathvista", "mathvision", "mmmu"]


class Report:
    """Collects ✓ / ⚠ / ✗ lines; only ✗ (required) failures fail the run."""

    def __init__(self) -> None:
        self.failures: List[str] = []
        self.warnings: List[str] = []

    def section(self, title: str) -> None:
        print(f"── {title} " + "─" * max(0, 52 - len(title)))

    def ok(self, msg: str) -> None:
        print(f"  ✓  {msg}")

    def info(self, msg: str) -> None:
        print(f"     {msg}")

    def warn(self, msg: str) -> None:
        print(f"  ⚠  {msg}")
        self.warnings.append(msg)

    def fail(self, msg: str) -> None:
        print(f"  ✗  {msg}")
        self.failures.append(msg)


# ── 1. Environment ────────────────────────────────────────────────────────────

def check_environment(r: Report) -> Dict[str, str]:
    r.section("Environment")
    versions = {"python": platform.python_version()}
    r.ok(f"python  {versions['python']}")
    for pkg in ["torch", "transformers", "trl", "peft", "accelerate", "datasets"]:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = getattr(mod, "__version__", "?")
            r.ok(f"{pkg}  {versions[pkg]}")
        except Exception as e:                       # ImportError or a broken install
            versions[pkg] = None
            hint = "  →  pip install trl" if pkg == "trl" else ""
            r.fail(f"{pkg} cannot be imported: {type(e).__name__}: {e}{hint}")

    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            name = torch.cuda.get_device_name(0)
            versions["gpu"] = name
            major, minor = torch.cuda.get_device_capability(0)
            r.ok(f"GPU  {name}  total {total / 2**30:.1f} GiB, free {free / 2**30:.1f} GiB, "
                 f"compute capability {major}.{minor}")
            if total / 2**30 < 20:
                r.warn(f"{name} has only {total / 2**30:.1f} GiB — the 7B model's bf16 weights "
                       "alone need ~16.6 GB. Fine for Tasks 0–2 (no GPU work); Tasks 3–6 need "
                       "an L4 (22.5 GiB) or larger")
            elif total - free > 2 * 2**30:
                r.warn(f"{(total - free) / 2**30:.1f} GiB already in use by another process "
                       "(e.g. a running eval) — fine for preflight, not for the smoke test")
            if major < 8:
                r.warn(f"compute capability {major}.{minor} < 8.0: no native bf16 (it would be "
                       "emulated, very slowly); E4.1 and E4.2 assume bf16")
        else:
            r.warn("no CUDA GPU visible — fine for preflight, required from Task 3 on")
    except Exception as e:
        r.warn(f"GPU query failed: {e}")
    return versions


# ── 2. E4.1 adapter ───────────────────────────────────────────────────────────

def check_adapter(r: Report, cfg: Dict[str, Any]) -> None:
    r.section("E4.1 adapter")
    adapter = Path(str(cfg["grpo"]["sft_adapter"])).expanduser()
    if not adapter.is_dir():
        r.fail(f"grpo.sft_adapter not found: {adapter}  (is Drive mounted?)")
        return
    r.ok(f"adapter dir  {adapter}")

    cfg_file = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    absent = [f for f in (cfg_file, weights) if not f.is_file()]
    for f in absent:
        r.fail(f"missing {f.name} in {adapter}")
    if absent:
        return

    acfg = json.loads(cfg_file.read_text())
    lc = cfg["lora"]
    expect = {
        "base_model_name_or_path": cfg["model"]["name"],
        "r": lc["r"],
        "lora_alpha": lc["lora_alpha"],
    }
    for key, want in expect.items():
        got = acfg.get(key)
        if got == want:
            r.ok(f"{key} = {got}")
        else:
            r.fail(f"adapter_config {key} = {got!r}, config.yaml expects {want!r}")
    tm = acfg.get("target_modules")
    tm_set = set(tm) if isinstance(tm, list) else {tm}
    if tm_set == set(lc["target_modules"]):
        r.ok(f"target_modules = {sorted(tm_set)}")
    else:
        r.fail(f"adapter target_modules {sorted(map(str, tm_set))} ≠ config.yaml "
               f"{sorted(lc['target_modules'])}")

    try:
        from safetensors import safe_open
        n = 0
        with safe_open(str(weights), framework="pt") as fh:
            for k in fh.keys():
                shape = fh.get_slice(k).get_shape()
                p = 1
                for d in shape:
                    p *= d
                n += p
        if n == EXPECTED_TRAINABLE:
            r.ok(f"adapter parameters = {n:,}  (matches E4.1 trainable count)")
        else:
            r.fail(f"adapter has {n:,} parameters, expected {EXPECTED_TRAINABLE:,}")
    except Exception as e:
        r.fail(f"could not read {weights.name}: {e}")


# ── 3. E4.1 eval outputs ──────────────────────────────────────────────────────

def check_e41_evals(r: Report, cfg: Dict[str, Any]) -> None:
    r.section("E4.1 eval outputs")
    run_dir = Path(str(cfg["grpo"]["sft_adapter"])).expanduser().parent
    resolved = run_dir / "config_resolved.yaml"
    try:
        import yaml
        rcfg = yaml.safe_load(resolved.read_text()) if resolved.is_file() else cfg
        if not resolved.is_file():
            r.warn(f"{resolved.name} not in run dir — using current config.yaml for expected counts")
    except Exception as e:
        r.warn(f"could not read {resolved}: {e}")
        rcfg = cfg

    for bench in E41_BENCHES:
        f = run_dir / f"eval_{bench}.jsonl"
        expected = (rcfg.get("eval", {}).get(bench) or {}).get("max_samples")
        if not f.is_file():
            r.warn(f"{bench}: {f.name} missing (not needed for E4.2, which re-evaluates SFT)")
            continue
        ids, bad = [], 0
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ids.append(str(json.loads(line)["id"]))
                except (json.JSONDecodeError, KeyError):
                    bad += 1
        uniq = len(set(ids))
        dup = len(ids) - uniq
        detail = f"{uniq} unique ids" + (f", {dup} duplicates" if dup else "") + \
                 (f", {bad} unparseable lines" if bad else "")
        if expected is None or uniq >= expected:
            r.ok(f"{bench}: complete ({detail}; expected {expected})")
        else:
            r.warn(f"{bench}: incomplete — {detail}, expected {expected}")


# ── 4. TRL GRPO API ───────────────────────────────────────────────────────────

def _field_help(field: dataclasses.Field) -> str:
    h = (field.metadata or {}).get("help", "")
    return " ".join(str(h).split())


def check_trl(r: Report, cfg: Dict[str, Any]) -> None:
    r.section("TRL GRPOConfig / GRPOTrainer")
    try:
        from trl import GRPOConfig, GRPOTrainer
    except Exception as e:
        r.fail(f"cannot import GRPOConfig/GRPOTrainer from trl: {e}")
        return

    fields = {f.name: f for f in dataclasses.fields(GRPOConfig)}
    grpo = {k: v for k, v in cfg["grpo"].items() if k not in NON_TRL_KEYS}

    # 4a. every key we set is a real field
    for k in list(grpo):
        if k not in fields and k in NULL_OK_IF_ABSENT and grpo[k] is None:
            r.ok(f"GRPOConfig.{k}: field absent in this TRL and config sets null — "
                 "prompts are never truncated; key will be dropped")
            del grpo[k]
    missing = [k for k in grpo if k not in fields]
    for k in grpo:
        if k in fields:
            r.ok(f"GRPOConfig.{k}")
    for k in missing:
        r.fail(f"GRPOConfig has no field '{k}' (installed trl) — rename or drop it in config.yaml grpo:")
    for k in PLAN_EXTRA_FIELDS:
        if k in fields:
            r.ok(f"GRPOConfig.{k}  (used by the plan, not set in config.yaml)")
        else:
            r.fail(f"GRPOConfig has no field '{k}', which the plan relies on")

    # 4b. how reward scaling is expressed in this version
    if "scale_rewards" in fields:
        f = fields["scale_rewards"]
        r.info(f"scale_rewards: type={getattr(f.type, '__name__', f.type)}, default={f.default!r}")
        if _field_help(f):
            r.info(f"  help: {_field_help(f)[:300]}")

    # 4c. loss_type accepts and implements dr_grpo
    if "loss_type" in fields:
        h = _field_help(fields["loss_type"])
        r.info(f"loss_type default={fields['loss_type'].default!r}")
        try:
            src = inspect.getsource(importlib.import_module(GRPOTrainer.__module__))
            if '"dr_grpo"' in src or "'dr_grpo'" in src:
                r.ok("GRPOTrainer implements loss_type='dr_grpo'")
            else:
                r.fail("GRPOTrainer source has no 'dr_grpo' branch — this TRL version "
                       "does not implement the Dr. GRPO loss")
        except (OSError, TypeError) as e:
            r.warn(f"could not read GRPOTrainer source ({e}); help says: {h[:200]}")

    # 4d. the whole block actually constructs (runs GRPOConfig's own validation,
    #     e.g. batch divisible by num_generations, accepted scale_rewards values)
    if not missing:
        try:
            import torch
            bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        except Exception:
            bf16 = False
        with tempfile.TemporaryDirectory() as tmp:
            try:
                gc = GRPOConfig(output_dir=tmp, report_to="none", bf16=bf16, **grpo)
                r.ok(f"GRPOConfig(**grpo) constructs (bf16={bf16})")
                for k in ("loss_type", "scale_rewards", "beta", "num_generations",
                          "steps_per_generation", "generation_batch_size",
                          "max_prompt_length", "max_completion_length"):
                    if hasattr(gc, k):
                        r.info(f"resolved {k} = {getattr(gc, k)!r}")
                pdb, ga, ng = gc.per_device_train_batch_size, gc.gradient_accumulation_steps, gc.num_generations
                r.info(f"→ {pdb * ga} completions = {pdb * ga // ng} prompts × {ng} generations per optimizer step")
            except Exception as e:
                r.fail(f"GRPOConfig(**grpo) rejected the config: {type(e).__name__}: {e}")

    # 4e. trainer takes a PEFT config and multimodal inputs
    try:
        params = inspect.signature(GRPOTrainer.__init__).parameters
        for p in ("model", "reward_funcs", "train_dataset", "processing_class", "peft_config"):
            if p in params:
                r.ok(f"GRPOTrainer(..., {p}=...)")
            else:
                r.fail(f"GRPOTrainer.__init__ has no '{p}' argument")
        src = inspect.getsource(importlib.import_module(GRPOTrainer.__module__))
        if "image" in src:
            r.ok("GRPOTrainer source handles images (VLM path present)")
        else:
            r.fail("GRPOTrainer source never mentions images — no VLM support in this TRL")
    except Exception as e:
        r.warn(f"could not inspect GRPOTrainer: {e}")


# ── 5. Task-1 inputs ──────────────────────────────────────────────────────────

def check_images(r: Report, cfg: Dict[str, Any]) -> None:
    r.section("Task 1 inputs (LLaVA-CoT images)")
    d = cfg["sft"].get("local_image_dir")
    if not d:
        r.warn("sft.local_image_dir not set — needed for Task 1")
        return
    p = Path(str(d)).expanduser()
    if not p.is_dir():
        r.warn(f"{p} not found — run `python setup.py` before Task 1. Task 1 must parse all "
               "98,582 rows as E4.1 did; missing images change the rebuilt SFT ids")
        return
    marker = p / ".llava_cot_extract_complete"
    if marker.exists():
        r.ok(f"images extracted at {p}  ({marker.read_text().split(chr(10))[1].strip()})")
    else:
        r.warn(f"{p} exists but has no extraction marker — extraction may be partial; "
               "re-run `python setup.py` before Task 1")
    tops = sorted(x.name for x in p.iterdir() if x.is_dir())
    r.info(f"top-level image folders: {', '.join(tops[:20])}" + (" …" if len(tops) > 20 else ""))


# ── 6. Output root and provenance ─────────────────────────────────────────────

def check_output(r: Report, cfg: Dict[str, Any]) -> None:
    r.section("Output root and provenance")
    out = Path(str(cfg["output_root"])).expanduser() / "e4_2"
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".preflight_write_test"
        probe.write_text("ok")
        probe.unlink()
        r.ok(f"writable: {out}")
    except Exception as e:
        r.fail(f"cannot write to {out}: {e}")
    if not str(out.resolve()).startswith("/content/drive"):
        r.warn(f"{out} is not on Google Drive — checkpoints are lost when Colab restarts; "
               "pass --set output_root=/content/drive/MyDrive/MMRM/research_stage_04/outputs")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        r.ok(f"git commit {commit}" + ("  (uncommitted changes present)" if dirty else ""))
    except Exception:
        r.warn("not a git checkout — commit hash cannot be recorded")


def main() -> None:
    p = base_argparser("E4.2 Task 0 — preflight checks (read-only)")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])
    if "grpo" not in cfg:
        sys.exit("✗  config.yaml has no `grpo:` block")

    print("\n╔══ E4.2 Preflight ═════════════════════════════════════╗")
    r = Report()
    check_environment(r)
    check_adapter(r, cfg)
    check_e41_evals(r, cfg)
    check_trl(r, cfg)
    check_images(r, cfg)
    check_output(r, cfg)
    print("╚═══════════════════════════════════════════════════════╝\n")

    if r.failures:
        print(f"✗  {len(r.failures)} required check(s) failed:")
        for m in r.failures:
            print(f"   - {m}")
        sys.exit(1)
    print("✓  All required checks passed"
          + (f"  ({len(r.warnings)} warning(s) above)" if r.warnings else "") + ".")


if __name__ == "__main__":
    main()
