# E4.6 — Out-of-domain transfer test: plan

As of 2026-12-03 · repo: `research_stage_04` · GPU: Colab L4 (22.5 GB) · no training; evaluation of existing models

## Motivation

GRPO was trained only on GeoQA+ geometry multiple-choice problems (E4.2). So far we know it helps in-domain (+5.2 points on held-out GeoQA+) and does no measurable harm on three broad benchmarks (MathVista +2.1, MMMU 0.0, MathVision +2.3; none significant). Those benchmarks mix many domains, so they can hide a gain on nearby tasks or a cost on distant ones. E4.6 measures transfer **along a ladder of distance from the training domain**, with benchmarks chosen for it.

**Question.** How far does what GRPO learned on GeoQA+ carry? Specifically: does it carry to (1) geometry from a different source and answer format, (2) visual math outside geometry, (3) diagram understanding without much math, and (4) does it cost anything on basic perception (object hallucination)?

## Transfer ladder

| Rung | Benchmark (HF id, split) | Items | What it tests | Seen in SFT data? | Seen in RL data? |
| --- | --- | ---: | --- | --- | --- |
| **Near** | Geometry3K (`hiyouga/geometry3k`, test) | 598 of 601 | Geometry, different source, **free-form numeric answers** (not multiple choice) | No | No |
| **Mid** | ChartQA (`HuggingFaceM4/ChartQA`, test) | 300 | Visual math on charts (reading values, differences, ratios) | Yes (ChartQA train is in LLaVA-CoT) | No |
| **Mid–far** | AI2D (`lmms-lab-encoder/ai2d`, test) | 300 | Science-diagram understanding, multiple choice, little math | Yes (AI2D train is in LLaVA-CoT) | No |
| **Far** | POPE (`lmms-lab-encoder/POPE`, test) | 300 | Object hallucination on natural images, yes/no | No (COCO images, different questions) | No |
| *Free* | MathVista testmini, by task (existing outputs) | 1,000 | Geometry problem solving, figure QA, math word problems, textbook QA, VQA | Partly | GeoQA+-sourced items only |

Notes:

- **Geometry3K:** the 3 answers that are not numbers ("angles 2, 3, 6, and 7", "AD and BE", "∠3 ≅ ∠Z") are dropped. Surds and fractions (`5√3`, `\frac{5}{3}π`) are converted to numbers. Geometry3K is not part of LLaVA-CoT, so it is new to both SFT and RL.
- **ChartQA:** the 300 items are a seed-42 sample, half from the human-written and half from the machine-generated questions.
- **POPE:** 100 items each from the random, popular and adversarial splits, seed 42.
- **MathVerse was considered and left out.** Its plane-geometry items are taken from GeoQA, so some may overlap with our RL training data. Checking that would mean matching images against the RL split, which isn't worth it when Geometry3K tests the same rung cleanly.

## Models

| Model | Role | Priority |
| --- | --- | --- |
| SFT (E4.1 adapter) | baseline for the RL effect | **1** |
| SFT + GRPO (`grpo_s42`) | RL model | **1** |
| Instruct | separates SFT effects from RL effects; same-harness column as in E4.2 | 2 |
| RL-only (`rlonly_s42`) | does RL alone transfer? (secondary) | 3, optional |

## Method

- **Harness.** `E4_2_eval.py` gains the four benchmarks as new keys: `geometry3k`, `chartqa`, `ai2d`, `pope`. It keeps the same greedy decoding, 1,024 tokens, image cap and adapter loading. Outputs go to the existing `e4_2/eval/<tag>/` folders, so every model is paired on the same items, and a tag stays bound to one adapter. Default runs keep their current four benchmarks; the new ones run only when named with `--benchmarks`.
- **Prompts.** Question text as given. Option lines `A. …` for AI2D (as for GeoQA+), and a one-line answer hint for the other benchmarks:
  - Geometry3K: "a number";
  - ChartQA: "a number or a short phrase";
  - POPE: "yes or no".

  The same prompt goes to every model.
- **Scoring.** Every model is scored with the same lenient rule: the answer is read from the `<CONCLUSION>` block if there is one, otherwise from the final free-text answer, as for Instruct on GeoQA+ in E4.2/E4.3. For SFT and GRPO, which always write a CONCLUSION block, this is identical to a strict rule.

| Benchmark | Rule |
| --- | --- |
| Geometry3K | numeric match within 1% relative (answers are often rounded) |
| ChartQA | standard *relaxed accuracy*: numbers within 5%, otherwise exact match after normalisation |
| AI2D | option letter, or option text mapped to its letter |
| POPE | yes/no; accuracy, plus F1 and the share of "yes" answers as secondary |

  Unit tests cover each scorer on real answer formats before any GPU run.
- **Statistics.** Paired over items: exact McNemar tests and bootstrap 95% CIs. The bootstrap resamples whole images for POPE (each image carries several questions) and individual items elsewhere. Answers the scorer can't read are reported per benchmark, and the readability split (fixed or broken only by answer extraction) is reported as in E4.2.

## Pre-registered decision rule (fixed before any E4.6 evaluation)

Primary contrast on every rung: **Δ = GRPO − SFT**.

**Near rung (Geometry3K), the primary endpoint**, using the E4.2 thresholds:

| Verdict | Condition |
| --- | --- |
| RL gain transfers to new geometry | Δ ≥ +3 pts, CI lower > 0, McNemar p < 0.05 |
| Positive but below threshold | CI lower > 0, but Δ < +3 or p ≥ 0.05 |
| No measurable transfer | CI contains 0 |
| Negative transfer | CI upper < 0 |

**Mid, mid–far and far rungs (ChartQA, AI2D, POPE)**, worded as the E4.2 guardrails:

| Verdict | Condition |
| --- | --- |
| Transfer gain | CI lower > 0 |
| Confirmed cost | CI upper < 0 |
| No detectable change | CI contains 0; reported as "drops larger than \|CI lower\| ruled out" |

**Secondary (CIs, not tested):**

- the shape of Δ along the ladder;
- SFT − Instruct and GRPO − Instruct on every rung;
- RL-only − Instruct, if run;
- POPE F1 and yes-ratio (does RL make the model say "yes" more?);
- answer length and truncation per benchmark (links to E4.5);
- the readability split;
- MathVista by task for all four models (Part A).

**Power.** With about 25% of items flipping, the detectable effect is about 7 points at 300 items and about 5 points at 598 (Geometry3K). Small transfer effects of 1–3 points would read as "no detectable change". The guardrail wording says what size of drop is ruled out instead of claiming no effect.

## Reuse of earlier work

| Component | Reused? | Notes |
| --- | --- | --- |
| `E4_2_eval.py` harness, batched generation, tags, meta binding | **Yes, extended** | Four new benchmark keys; default benchmark list unchanged |
| Lenient answer reading (`common/rewards.py`), numeric matching (`common/scoring_logic.py`) | **Yes** | New per-benchmark scorers built on them |
| Statistics (`common/stats.py`), readability split, Instruct column (`E4_2_report.py`) | **Yes** | New `E4_6_report.py` built on the helpers |
| Existing MathVista outputs of all four models | **Yes**: Part A, no GPU | MathVista's own task labels |
| Adapters (SFT, GRPO, RL-only) | **Yes, unchanged** | No training |

**Where reuse does not fit, and why:**

- **New loaders and scorers are needed.** None of the four benchmarks has a loader yet, and each has its own answer format (free-form numbers with surds, relaxed chart accuracy, index-coded options, yes/no).
- **The E4.2 guardrail numbers are not re-run.** MathVista, MMMU and MathVision results stay as they are; E4.6 adds benchmarks and does not replace them.

## Tasks

1. **Part A (CPU):** MathVista by task for Instruct, SFT, GRPO and RL-only, from existing outputs (`E4_6_report.py --part-a`).
2. **Code:** loaders and scorers for the four benchmarks (`common/dataset_loaders.py`, `common/scoring_logic.py`), wired into `E4_2_eval.py`; unit tests on real answer formats; a CPU end-to-end test with the tiny model.
3. **Smoke test** on the L4: 20 items per benchmark with the SFT adapter under its own tag. Accept if answers are readable (no-answer rate ≤ 10%), scores are plausible against published numbers for Qwen2.5-VL-7B, and the batch sizes fit in memory.
4. **Runs** (each about 1.9 h per model on the L4):
   - SFT and GRPO first, so the primary contrast exists early (about 3.8 h);
   - then Instruct (about 2 h);
   - RL-only if time allows.
   - *Code done (2026-12-03):*
     - Loaders: `common/dataset_loaders.py` `load_geometry3k / load_chartqa / load_ai2d / load_pope`. Each picks items from metadata columns first, seeded; POPE ids use the row index because `question_id` repeats across categories.
     - Scorers: `common/scoring_logic.py` `score_* / extract_*`, including a numeric-expression parser for surds, fractions, mixed numbers and π.
     - Wiring: `E4_2_eval.py` takes the new `--benchmarks` keys; sizes come from `eval.<bench>.max_samples` and batch sizes from `eval_e4_2`.
     - `E4_6_report.py` (Part A and the ladder).
     - Tests: `tests/test_transfer_scoring.py`, `tests/test_e4_6_verdict.py`; 203 tests pass.
     - Checks: all four loaders were run on the real datasets (598 / 300 / 300 / 300 items; ChartQA 150 human + 150 machine; POPE 100 per category on 230 images). CPU end-to-end with the tiny model: harness → scorers → report.
5. **Report:** `E4_6_report.py` (verdicts per the rule above, ladder figure), write-up `docs/E4_6_TRANSFER.md`, README row and progress log.
   - *Result (2026-12-04):* SFT, GRPO and Instruct run on all four benchmarks (RL-only not run).
     - **Geometry3K: negative transfer**, Δ = −4.0 [−7.5, −0.5], p = 0.034. SFT = Instruct (40.1%), so the loss comes from RL.
     - ChartQA, AI2D, POPE: no detectable change; drops larger than 2.0 points ruled out on each.
     - Added after the result, exploratory: Geometry3K error breakdown and answer-type split, the 5% tolerance check from the Risks table, MathVista geometry by source dataset, and a Part A readability split.
     - Write-up: `docs/E4_6_TRANSFER.md`.

## Risks

| Risk | Sign | Response |
| --- | --- | --- |
| Tagged models answer free-form benchmarks in a format the scorer can't read | high no-answer rate in the smoke test | Fix the scorer before full runs; report the readability split |
| Prompt hint conflicts with the tag format | SFT/GRPO stop writing tags | Smoke test checks tag rate; the hint is a single neutral line |
| Geometry3K rounding mismatches | many near-misses at 1% | Report how many misses are within 5% as a sensitivity check |
| Time | — | Priority order above; the primary contrast needs about 3.8 h |
