# Stage 4 — Reinforcement Learning Post-Training

Roadmap stage 4 (9 Nov – 22 Nov 2026).  
Model: **Qwen2.5-VL-7B-Instruct** · GPU: Colab L4 (22.5 GB)

## Experiments

| ID   | Script                   | Status | Description |
|------|--------------------------|--------|-------------|
| E4.1 | `E4_1_sft_baseline.py`   | ✅     | SFT on LLaVA-CoT-100k; eval on MathVista / MathVision / MMMU — [report](docs/E4_1_SFT.md) |
| E4.2 | `E4_2_grpo.py`           | 🟡 pilot (1 seed) | GRPO (TRL, Dr. GRPO) on the E4.1 SFT adapter; held-out GeoQA+ — [report](docs/E4_2_GRPO.md), [plan](docs/E4_2_PLAN.md) |
| E4.3 | `E4_3_cold_start.py`     | 🟡 pilot (1 seed) | Ablation: cold start (SFT → GRPO) vs RL-only (GRPO from Instruct) — [report](docs/E4_3_COLD_START.md), [plan](docs/E4_3_PLAN.md) |
| E4.4 | `E4_4_grounding_check.py` | ⛔ stopped at go/no-go | Novel reward component (grounding-consistency): metric failed its validity check, no training run — [report](docs/E4_4_GROUNDING.md), [plan](docs/E4_4_PLAN.md) |
| E4.5 | `E4_5_overthinking.py`   | ✅ (1 seed) | Accuracy vs reasoning-length audit: length audit + early-answer probe — [report](docs/E4_5_OVERTHINKING.md), [plan](docs/E4_5_PLAN.md) |
| E4.6 | `E4_6_report.py`         | ✅ (1 seed) | Out-of-domain transfer ladder (Geometry3K → ChartQA → AI2D → POPE) + MathVista by task/source — [report](docs/E4_6_TRANSFER.md), [plan](docs/E4_6_PLAN.md) |
| E4.7 | —                        | ⏸ future work | MAVERIC-style quality-aware RL prompt selection: designed (CPU-only curation), not run — [plan](docs/E4_7_PLAN.md) |

**One-page summary of all results:** [`docs/STAGE4_SUMMARY.md`](docs/STAGE4_SUMMARY.md)

## Setup

```bash
# 1. Install dependencies
pip install torch torchvision transformers accelerate datasets peft trl \
            pyyaml huggingface_hub wandb flash-attn pillow packaging

#    E4.2 was run with these versions (TRL's GRPO API changes between releases):
pip install "trl==1.19.0" "transformers==5.22.1"

# 2. Validate environment
python setup.py
python E4_2_preflight.py          # E4.2 only: checks adapter, TRL GRPOConfig, data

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

## E4.2 — GRPO on the SFT checkpoint

Pipeline (all settings in the `grpo:` and `eval_e4_2:` blocks of `config.yaml`; put `--set` last):

```bash
OUT=/content/drive/MyDrive/MMRM/research_stage_04/outputs

# 0. Preflight (read-only): adapter, library versions, every GRPOConfig key vs the installed TRL
python E4_2_preflight.py --set output_root=$OUT

# 1. Held-out GeoQA+ splits (rebuilds the E4.1 SFT subset, splits by diagram; CPU only)
python E4_2_build_splits.py --assume-images-present

# 2. Rewards: unit tests, reference check, hand audit of 50 test labels
python -m pytest tests/ -q
python E4_2_label_audit.py reference-check
python setup.py --only-prefix geoqa+ --image-out-dir /content/drive/MyDrive/MMRM/research_stage_04/data/llava_cot_images
python E4_2_label_audit.py make-page          # then: E4_2_label_audit.py summarize <results.json>

# 3. Batched-generation parity check against the E4.1 batch-1 path (L4)
python E4_2_parity_check.py --set output_root=$OUT

# 4. SFT baseline with the E4.2 harness (same items and batches for every model)
python E4_2_eval.py --adapter $OUT/e4_1/<sft_run>/adapter_final --tag sft --set output_root=$OUT

# 5. GRPO: smoke test (5 steps), then the full run (resumable with the same --run-dir)
python E4_2_grpo.py --smoke --set output_root=$OUT
python E4_2_grpo.py --run-dir $OUT/e4_2/e4_2_grpo_s42 --set output_root=$OUT

# 6. Evaluate the final adapter and two checkpoints
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/adapter_final --tag grpo_s42 --set output_root=$OUT
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/checkpoints/checkpoint-50  --tag grpo_s42_ckpt50  --benchmarks geoqa_test --set output_root=$OUT
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/checkpoints/checkpoint-100 --tag grpo_s42_ckpt100 --benchmarks geoqa_test --set output_root=$OUT

# 7. Statistics, figures and the pre-registered verdict (CPU only)
python E4_2_report.py --set output_root=$OUT
```

Report outputs in `outputs/e4_2/report/`: `verdict.md`, `results_table.md/.csv`,
`extraction_split.md`, `mathvista_subsets.md`, `flips.md`, four figures and `summary.json`.

## Repository layout

```
research_stage_04/
├── config.yaml                 # all experiment parameters
├── setup.py                    # environment check + image setup (--only-prefix for subsets)
├── E4_1_sft_baseline.py        # SFT + eval (E4.1)
├── compare_runs.py             # paired comparison of two eval runs (E4.1)
├── E4_2_preflight.py           # E4.2 Task 0: environment / adapter / TRL checks
├── E4_2_build_splits.py        # E4.2 Task 1: held-out GeoQA+ RL and test splits
├── E4_2_label_audit.py         # E4.2 Task 2: reference check + hand label audit page
├── E4_2_parity_check.py        # E4.2 Task 3: batched vs batch-1 generation parity
├── E4_2_eval.py                # E4.2 Task 4: one evaluation harness for every model (E4.6 benchmarks via --benchmarks)
├── E4_2_grpo.py                # E4.2 Task 5: GRPO training (TRL)
├── E4_2_report.py              # E4.2 Task 7: statistics, figures, verdict
├── E4_3_cold_start.py          # E4.3: RL-only GRPO from the Instruct model (wraps E4_2_grpo.py)
├── E4_3_report.py              # E4.3: cold start vs RL-only, verdict
├── E4_4_grounding_check.py     # E4.4 Task 1: grounding metric on existing outputs, hand check, go/no-go
├── E4_5_overthinking.py        # E4.5: length audit, early-answer probe (cut reasoning, force CONCLUSION)
├── E4_5_report.py              # E4.5: probe statistics, figure, verdict
├── E4_6_report.py              # E4.6: transfer ladder verdicts, Geometry3K diagnostics, MathVista by task/source
├── common/
│   ├── config.py               # config loading, run dirs, seeds
│   ├── dataset_loaders.py      # SFT data + eval benchmarks incl. E4.6 Geometry3K / ChartQA / AI2D / POPE
│   ├── scoring_logic.py        # answer extraction + accuracy (incl. numeric expressions, relaxed ChartQA)
│   ├── collator.py             # VLM data collator (label masking)
│   ├── e4_2_data.py            # GeoQA+ choice parsing and CONCLUSION → label
│   ├── rewards.py              # GRPO accuracy and format rewards (= GeoQA+ scorer)
│   ├── batched_generate.py     # batched greedy generation (left padding, resumable, optional assistant prefix)
│   ├── grounding.py            # E4.4 caption grounding metric (entities, precision / recall / F0.5)
│   ├── overthinking.py         # E4.5 reasoning cuts, probe prompts, length-audit helpers
│   └── stats.py                # paired bootstrap (item / cluster, 0/1 or continuous), McNemar, Wilson
├── tests/                      # pytest: rewards, scoring, stats, verdict rules, grounding metric, transfer scorers
├── docs/                       # plans and write-ups (E4_1_SFT, E4_2_PLAN, E4_2_GRPO, E4_3_PLAN, E4_3_COLD_START, E4_4_PLAN, E4_4_GROUNDING, E4_5_PLAN, E4_5_OVERTHINKING, E4_6_PLAN, E4_6_TRANSFER, E4_7_PLAN, STAGE4_SUMMARY)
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

## Results — E4.2 (Instruct → SFT → SFT + GRPO, pilot, 1 seed)

GRPO (Dr. GRPO loss, no KL, 8 completions per prompt) on 480 held-out GeoQA+ prompts, 120 steps
(197.5 min on one L4), starting from the E4.1 adapter. All three models (the Instruct model without adapter, SFT,
SFT + GRPO) evaluated with `E4_2_eval.py`: same items, prompt, batched greedy decoding and batch
composition. Decision rule fixed before
training (`docs/E4_2_PLAN.md`); full write-up in [`docs/E4_2_GRPO.md`](docs/E4_2_GRPO.md).

| Benchmark (n) | Role | Instruct¹ | SFT | SFT + GRPO | Δ GRPO − SFT [95% CI] | McNemar p | Δ GRPO − Instruct [95% CI]¹ |
|---|---|---:|---:|---:|---|---:|---|
| GeoQA+ held-out test (400) | primary | 69.5%² | 71.5% | 76.8% | **+5.2** [+0.3, +10.3]³ | 0.046 | +7.2 [+2.5, +12.2], p = 0.002 |
| MathVista testmini (1000) | guardrail | 61.4% | 61.2% | 63.3% | +2.1 [−0.4, +4.5] | — | +1.9 [−0.9, +4.7] |
| MMMU validation (300) | guardrail | 51.0% | 50.7% | 50.7% | 0.0 [−5.0, +5.3] | — | −0.3 [−5.7, +5.0] |
| MathVision test (300) | secondary | 23.7% | 20.3% | 22.7% | +2.3 [−3.0, +7.7] | — | −1.0 [−6.7, +4.7] |

¹ Qwen2.5-VL-7B-Instruct without adapter, same harness, items and batches; context, not part of the
pre-registered comparison. These values differ from the E4.1 table above (one item at a time vs
batched decoding); compare within one table only.
² Lenient scorer (also reads free-text answers), because the Instruct model writes no CONCLUSION
block; SFT and GRPO score identically under the strict and lenient rules. 3.2% of the Instruct
model's answers could not be read.
³ Bootstrap over the 225 diagrams the 400 test items are drawn on.

- **Verdict (pre-registered rule): RL helps (pilot)** — Δ ≥ +3 pts, CI lower bound > 0, p < 0.05 —
  with a thin margin; no transfer cost on MathVista or MMMU.
- **The RL stage, not SFT, moved in-domain accuracy:** on GeoQA+ SFT adds +2.0 pts over Instruct
  (not significant), GRPO another +5.2; SFT + GRPO beats the original Instruct model by +7.2 pts
  (p = 0.002), with no significant change on MathVista, MMMU or MathVision.
- **Learning curve** (GeoQA+ test): 71.5% (SFT) → 73.0% (step 50) → 74.5% (step 100) → 76.8% (step 120).
- **Format vs reasoning.** 5 of GRPO's 61 GeoQA+ fixes are answers SFT stated unreadably. On answers
  both models stated readably the gain is +4.0 pts [−1.0, +9.0] (p = 0.125): mostly reasoning, but
  that part alone is not confirmed by one seed. About half of the MathVista and MathVision trends
  is readability (readable-only +1.1 and +1.3 pts).
- **Shorter answers:** 7–15% fewer tokens on every benchmark; four-tag format kept (≥ 99%).
- **Limits:** one seed; effect below the test's 80%-power detectable effect (≈ 7 pts), so it is
  likely overestimated. Multi-seed replication was not run (time).

## Results — E4.3 (cold start vs RL-only, pilot, 1 seed per arm)

RL-only = the same GRPO run as E4.2 (prompts, order, steps, LR, seed, loss), started from the Instruct
model with a fresh LoRA instead of the SFT adapter; accuracy reward read leniently (free-text answers
accepted, identical to the strict rule when a CONCLUSION block exists). GeoQA+ scored with the lenient
rule for every model. Decision rule fixed before the run (`docs/E4_3_PLAN.md`); write-up in
[`docs/E4_3_COLD_START.md`](docs/E4_3_COLD_START.md).

| Benchmark (n) | Instruct | SFT | Cold start | RL-only | Cold start − RL-only [95% CI] | RL-only − Instruct [95% CI] |
|---|---:|---:|---:|---:|---|---|
| GeoQA+ test, lenient (400) | 69.5% | 71.5% | 76.8% | 72.0% | **+4.8 [−0.3, +10.0]**, p = 0.070 | +2.5 [−1.0, +6.1] |
| MathVista testmini (1000) | 61.4% | 61.2% | 63.3% | 61.6% | +1.7 [−1.1, +4.5] | +0.2 [−1.4, +1.7] |
| MMMU validation (300) | 51.0% | 50.7% | 50.7% | 49.3% | +1.3 [−4.0, +7.0] | −1.7 [−5.0, +1.7] |
| MathVision test (300) | 23.7% | 20.3% | 22.7% | 26.7% | −4.0 [−10.3, +2.0] | +3.0 [−1.3, +7.7] |

- **Verdict (pre-registered): no measurable benefit of the cold start** — a near miss in its favour
  (CI just includes 0; detectable effect ≈ 7 pts).
- **Neither stage alone helped measurably; together they did:** SFT − Instruct +2.0 (n.s.), RL-only −
  Instruct +2.5 (n.s.), cold start − Instruct +7.2 [+2.5, +12.2] (p = 0.002; +5.5 on readable answers).
- **RL-only learned little:** flat test curve (69.5 → 72.0%), training accuracy 0.68 → 0.60 on the same
  prompts where the cold start rose, longer answers (421 → 449 tokens), ~5% of completions truncated,
  never adopted the four-tag format, lower sampling entropy.
- **No transfer cost** for RL-only on MathVista or MMMU.

## Results — E4.4 (grounding-consistency reward, stopped at the go/no-go check)

Planned: add a rule-based reward (0.2 × F0.5) for caption facts supported by the question or the GPT-4o
reference caption to the E4.2 run. Before any GPU time, the metric had to pass three pre-registered checks on
existing outputs (`docs/E4_4_PLAN.md`); write-up in [`docs/E4_4_GROUNDING.md`](docs/E4_4_GROUNDING.md).

| GeoQA+ test (400), greedy captions | SFT | GRPO step 50 | GRPO step 100 | GRPO final |
|---|---:|---:|---:|---:|
| Caption precision (mean) | 0.957 | 0.970 | 0.966 | 0.962 |
| Captions with ≥ 1 unsupported entity | 31.5% | 23.8% | 29.0% | 28.0% |
| Accuracy: no flag / ≥ 1 flag | 73.0 / 68.3% | 74.1 / 69.5% | 75.4 / 72.4% | 78.5 / 72.3% |

- **NO-GO:** in a 20-item hand check only **5 / 18 flagged entities were real errors (27.8%, CI 12.5–50.9%)**,
  against > 50% required. Most flags were true facts that neither the question nor the reference caption
  states (relation/shape words 0 / 5 real). Reference captions: 15% wrong (passes); room to improve: passes.
- **GRPO did not change caption grounding:** precision Δ +0.005 [−0.002, +0.013] (225 diagrams).
- Trained on this signal the model would mainly learn to drop true observations; no training run was made.
  A grounding reward needs real diagram annotations or an image-based judge.

## Results — E4.5 (overthinking audit, 1 seed per model)

Early-answer probe (GeoQA+ test, 400 items): each model's own greedy answer is cut after 0–100% of its
reasoning tokens and the model is forced to conclude. Valid (100% cut reproduces 400/400 SFT and 392/400
GRPO answers). Decision rule fixed before the run (`docs/E4_5_PLAN.md`); write-up in
[`docs/E4_5_OVERTHINKING.md`](docs/E4_5_OVERTHINKING.md).

| Accuracy with this much reasoning | 0% | 25% | 50% | 75% | final | Δ_tail = final − 75% [95% CI] | Abandoned correct / late fixes |
|---|---:|---:|---:|---:|---:|---|---|
| SFT (211 reasoning tokens) | 54.5% | 61.3% | 61.3% | 63.7% | 71.5% | **+7.8 [+1.7, +13.7]** | 39 / 66 |
| SFT + GRPO (158 tokens) | 61.3% | 62.5% | 62.0% | 63.0% | 76.8% | **+13.8 [+8.7, +19.0]** | 16 / 69 |

- **Verdict (pre-registered), both models: reasoning used to the end** — no overthinking on average; the gain
  comes in the last quarter of the reasoning, where the computation is finished.
- **GRPO abandons correct answers less often:** −5.8 pts [−9.2, −2.4] vs SFT (late fixes unchanged), about the
  size of its accuracy gain. GRPO's forced answer before any reasoning already equals its final answer on 72%
  of items (SFT 52%).
- **Length audit (all models, four benchmarks):** GRPO cut reasoning by ~25% on every benchmark; once lengths
  are compared within each model, same-style models show no consistent "longer answer = wrong answer" effect.
  Untagged models hit the 1,024-token limit on up to 9% of items.

## Results — E4.6 (out-of-domain transfer, 1 seed per model)

Transfer ladder of increasing distance from the RL data (GeoQA+ geometry, multiple choice). Same harness,
prompt and lenient scorer for every model; decision rule fixed before any run (`docs/E4_6_PLAN.md`);
write-up in [`docs/E4_6_TRANSFER.md`](docs/E4_6_TRANSFER.md).

| Rung | n | Instruct | SFT | SFT + GRPO | Δ GRPO − SFT [95% CI] | Verdict (pre-registered) |
|---|---:|---:|---:|---:|---|---|
| Near: Geometry3K (free-form numeric) | 598 | 40.1% | 40.1% | 36.1% | **−4.0 [−7.5, −0.5]**, p = 0.034 | **Negative transfer** |
| Mid: ChartQA | 300 | 87.7% | 86.7% | 87.3% | +0.7 [−2.0, +3.3] | No detectable change (drops > 2.0 ruled out) |
| Mid–far: AI2D | 300 | 74.3% | 78.7% | 80.7% | +2.0 [−2.0, +6.0] | No detectable change (drops > 2.0 ruled out) |
| Far: POPE | 300 | 82.3% | 83.3% | 83.3% | 0.0 [−2.0, +2.0] | No detectable change (drops > 2.0 ruled out) |

- **The RL gain does not carry to new geometry.** On Geometry3K, SFT = Instruct (240/598 each), so the loss is from RL;
  GRPO − Instruct −4.0 [−8.0, 0.0]. Not a scoring artefact: no unreadable answers, unchanged at 5% tolerance
  (−4.2), same for integer and non-integer answers.
- **The gain on MathVista geometry is tied to GeoQA-family sources** (exploratory): GeoQA+ +11.3, UniGeo +6.5,
  Geometry3K (multiple choice) 0.0, GEOS −4.5.
- **No cost on charts, science diagrams or hallucination;** POPE yes-ratio unchanged (38.0 vs 38.7%).
- MathVista visual QA: GRPO − SFT +8.4 [+3.4, +13.4] (post hoc subset; readability split pending).

## Progress log

| Date | Experiment | Result | Decision it informs |
|---|---|---|---|
| 2026-11-29 | E4.1 SFT vs Instruct | No accuracy change on MathVista / MathVision / MMMU (Δ 0.0, −1.0, −1.2 pts, all n.s.); format learned | SFT adapter adopted as E4.2 starting point; no accuracy head start from SFT, which makes E4.3 (RL from Instruct) a key comparison |
| 2026-11-29 | E4.2 Tasks 0–4 | Splits (2,464 RL / 400 test, diagram-disjoint), labels audited (0/49 wrong), batched eval accepted (bf16 batch drift diagnosed), SFT baseline 71.5% on GeoQA+ | Harness fixed for all E4.2 models |
| 2026-11-30 | E4.2 GRPO pilot (seed 42) | GeoQA+ +5.2 pts [+0.3, +10.3], p = 0.046 → "RL helps (pilot)"; no transfer cost; readable-only gain +4.0 [−1.0, +9.0] | RL is worth pursuing on this setup; the reasoning gain needs replication (seeds 43/44) before it is a finding |
| 2026-11-30 | E4.2 replication | Seeds 43/44 not run (time constraint) | E4.2 stays "pilot (1 seed)"; claims limited to pilot evidence |
| 2026-11-30 | E4.2 Instruct comparison (same harness) | GeoQA+ (lenient scorer): Instruct 69.5% → SFT 71.5% (+2.0, n.s.) → GRPO 76.8% (+7.2 vs Instruct, p = 0.002); general benchmarks unchanged | The in-domain gain comes from the RL stage, not SFT; E4.3 (RL directly from Instruct) tests whether SFT is needed at all |
| 2026-12-01 | E4.3 cold start vs RL-only (seed 42) | Cold start 76.8% vs RL-only 72.0% on GeoQA+, Δ +4.8 [−0.3, +10.0], p = 0.070 → "no measurable benefit" (near miss); RL-only − Instruct +2.5 n.s.; no transfer cost | Keep the SFT cold start for later RL experiments: only SFT → GRPO beat Instruct significantly; RL-only's long, unstructured answers wasted budget. Replication (seeds) and an RL-only variant with a format prompt would settle it |
| 2026-12-03 | E4.4 grounding metric go/no-go | Hand check: 5/18 flagged entities real errors (27.8%) < 50% required → NO-GO; GRPO left caption precision unchanged (+0.005, n.s.); flagged captions answered correctly less often (72.3 vs 78.5%, descriptive) | No grounding-reward run: a text reference caption is not a usable stand-in for the diagram. Revisit only with diagram annotations or an image judge (input for E5); move on to E4.5 |
| 2026-12-03 | E4.5 overthinking audit (probe + length audit) | Both models "reasoning used to the end" (Δ_tail SFT +7.8 [+1.7, +13.7], GRPO +13.8 [+8.7, +19.0]); GRPO abandons fewer correct answers (−5.8 pts [−9.2, −2.4]); GRPO's 25% shorter reasoning lost nothing it needed | No length penalty needed for these models. Target instead the derailed final step ("closest option" picks, wrong facts mid-reasoning): candidate filter for E4.7 |
| 2026-12-04 | E4.6 out-of-domain transfer ladder | Geometry3K −4.0 pts [−7.5, −0.5], p = 0.034 → "negative transfer" (SFT = Instruct, so the loss is from RL); ChartQA / AI2D / POPE no detectable change (drops > 2 pts ruled out); MathVista geometry gain only on GeoQA-family sources | RL on GeoQA+ alone learns something narrow. E4.7: diversify RL sources and add free-form items; Geometry3K becomes a standing guardrail. Optional: Geometry3K with options to separate option dependence from source specificity |
| 2026-12-05 | E4.7 quality-aware RL prompt selection | Not run (time). Design: score the GeoQA+ pool on CPU from each item's text and GPT-4o reference (reasoning reaches label, caption grounding, difficulty band, guess resistance) → MAVERIC Mahalanobis selection → smaller curated set, non-inferior to random-480 at about half the RL compute | Deferred to future work (thesis bridge MAVERIC → RL); plan with CPU gates in `docs/E4_7_PLAN.md` |
