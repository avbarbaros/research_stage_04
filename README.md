# Stage 4 — Reinforcement Learning Post-Training

Roadmap stage 4 (9 Nov – 22 Nov 2026).  
Model: **Qwen2.5-VL-7B-Instruct** · GPU: Colab L4 (22.5 GB)

## Experiments

| ID   | Script                   | Status | Description |
|------|--------------------------|--------|-------------|
| E4.1 | `E4_1_sft_baseline.py`   | ✅     | SFT on LLaVA-CoT-100k; eval on MathVista / MathVision / MMMU |
| E4.2 | `E4_2_grpo.py`           | —      | GRPO reproduction (VLM-R1 / EasyR1) |
| E4.3 | `E4_3_cold_start.py`     | —      | Ablation: cold-start CoT vs RL-only |
| E4.4 | `E4_4_reward_surgery.py` | —      | Novel reward component (grounding-consistency) |
| E4.5 | `E4_5_overthinking.py`   | —      | Accuracy vs reasoning-length audit |
| E4.6 | `E4_6_transfer.py`       | —      | Out-of-domain generalisation test |
| E4.7 | `E4_7_quality_rl.py`     | —      | MAVERIC-style quality-aware RL data selection |

## Setup

```bash
# 1. Install dependencies
pip install torch torchvision transformers accelerate datasets peft trl \
            pyyaml huggingface_hub wandb flash-attn pillow packaging

# 2. Validate environment
python setup.py

# 3. (Optional) login to HuggingFace for gated models
huggingface-cli login
```

## Image setup (one-time, Colab)

`Xkev/LLaVA-CoT-100k` stores images as 16 split zip parts in the HF repo
(**~170 GB** download, ~170 GB again once extracted). Run this **once**:

```bash
python setup.py
```

Image setup runs automatically as part of `python setup.py`. It streams the
archive part by part: each zip part (~10 GB) is downloaded to a local scratch dir
(`./data/_image_zip_parts`) only when extraction reaches it, images are extracted
straight into `sft.local_image_dir` from `config.yaml` (e.g. a Google Drive folder,
so they persist across Colab sessions), and each part is **deleted as soon as all
files stored in it are extracted**. Peak local disk use is ~3–4 parts (~40 GB), so
it fits in a 225 GB Colab session. Mount Drive first in a notebook cell:

```python
from google.colab import drive; drive.mount('/content/drive')
```

- Resumable: if Colab disconnects, re-run — finished files are skipped and parts
  containing only finished files are not downloaded again.
- `--keep-parts` keeps the zip parts instead of deleting them.
- `--parts-dir <dir>` changes the local scratch dir for parts.
- `--image-out-dir <dir>` overrides the destination from `config.yaml`.
- The Drive folder needs ~170 GB free.

To skip the image download (env checks only):

```bash
python setup.py --exclude-setup-images
```

When it finishes it prints the exact line to add to `config.yaml` or the
`--set` flag to use on the command line:

```bash
python E4_1_sft_baseline.py \
    --set sft.local_image_dir=/content/llava_cot_images \
    --set sft.max_samples=1000 \
    --set eval.mathvista.max_samples=100 \
    --set eval.mathvision.max_samples=100 \
    --set eval.mmmu.max_samples=100
```

Or set `local_image_dir` permanently in `config.yaml` and run without the flag.

## E4.1 — SFT Baseline

```bash
# Full run  (train on 50k samples, then eval)
python E4_1_sft_baseline.py

# Quick smoke-test (1k train, 100 eval each)
python E4_1_sft_baseline.py \
    --set sft.max_samples=1000 \
    --set eval.mathvista.max_samples=100 \
    --set eval.mathvision.max_samples=100 \
    --set eval.mmmu.max_samples=100

# Eval only from a saved checkpoint
python E4_1_sft_baseline.py \
    --mode eval \
    --checkpoint outputs/e4_1/<run_name>/adapter_final

# Re-score existing JSONL without GPU
python E4_1_sft_baseline.py \
    --mode analyze \
    --run-dir outputs/e4_1/<run_name>
```

Config overrides use dot-notation:
```bash
--set model.name=Qwen/Qwen2.5-VL-3B-Instruct  # smaller model
--set sft.per_device_train_batch_size=1         # if OOM
--set model.use_flash_attn=false                # if flash-attn not installed
```

## Repository layout

```
research_stage_04/
├── config.yaml                 # all experiment parameters
├── setup.py                    # environment check
├── E4_1_sft_baseline.py        # SFT + eval
├── common/
│   ├── config.py               # config loading, run dirs, seeds
│   ├── dataset_loaders.py      # SFT data + eval benchmarks
│   ├── scoring_logic.py        # answer extraction + accuracy
│   └── collator.py             # VLM data collator (label masking)
├── docs/                       # result write-ups
└── outputs/                    # git-ignored run artifacts
```

## Results — E4.1 (base vs SFT)

Same pipeline for both models: identical items (seed 42), prompt (image + question, no
answer-format instruction), greedy decoding, `max_new_tokens` 1024, `max_pixels` 1280·28·28,
rule-based scoring (`common/scoring_logic.py`, final version of 2026-11-29). Δ = SFT − base,
paired over items: 95% bootstrap CI and exact McNemar test (`compare_runs.py`).

| Benchmark (n)        | Base (Instruct) | After SFT | Δ [95% CI]          | McNemar p | Items flipped |
|----------------------|----------------:|----------:|---------------------|----------:|--------------:|
| MathVista testmini (1000) | 61.8%      | 61.8%     | 0.0 [−2.9, +2.9]    | 1.00      | 218 (22%)     |
| MathVision test (300)     | 26.7%      | 25.7%     | −1.0 [−6.7, +5.0]   | 0.82      | 79 (26%)      |
| MMMU validation (500)     | 51.2%      | 50.0%     | −1.2 [−5.8, +3.4]   | 0.67      | 136 (27%)     |

- **SFT changed form, not accuracy.** LoRA SFT on 50k LLaVA-CoT examples (1 epoch) produced no
  detectable accuracy change; on MathVista it rules out effects larger than ~±3 pts. It did change
  the response format (four-tag SUMMARY/CAPTION/REASONING/CONCLUSION) and length (MathVista mean
  989 vs 624 characters). Many items flip in both directions with zero net effect.
- **Extraction caveat.** The base model, which answers in free text, still has a higher
  "no answer extracted" rate (MathVision 8.0% vs 4.0%, MMMU 5.6% vs 2.4%); at most this could
  add ~1.5 pts to the base model's MMMU score.
- **Not comparable to published numbers.** Qwen reports MathVista 68.2 / MathVision 25.1 /
  MMMU 58.6 for this model, using different prompts, GPT-based answer extraction and no image cap.
  Every model in this stage goes through the pipeline above, so comparisons within the stage are fair.
- Runs: `outputs/e4_1/e4_1_base_eval_20261129_101147` (base) and
  `outputs/e4_1/e4_1_sft_baseline_20261127_191312` (SFT; `adapter_final` is the E4.2 starting point).

These numbers are the baseline for all E4.2+ RL claims.
