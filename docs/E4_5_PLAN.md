# E4.5 — Overthinking audit (accuracy vs reasoning length): plan

As of 2026-12-03 · repo: `research_stage_04` · GPU: Colab L4 (22.5 GB) · no training; analysis of existing models

## Motivation

E4.2 found that GRPO made answers **shorter** (GeoQA+ training completions 341 → 303 tokens; test answers 7–15% shorter on every benchmark) while making them more accurate (+5.2 points on GeoQA+). In both models, longer answers are less often correct (GRPO by length quartile: 89 / 80 / 73 / 65%). E4.3's RL-only model went the other way: its answers got longer, about 5% hit the length limit, and it learned little.

The correlation between length and accuracy says little by itself, because harder problems get longer answers. E4.5 asks whether the reasoning the models write is **used**: would they reach the same answer with less of it, do they talk themselves **out of** a correct answer (overthinking), and did GRPO's shortening remove redundant reasoning or needed reasoning?

**Questions**

1. **How much of the written reasoning is needed?** If a model is stopped partway through its own reasoning and forced to answer, how does accuracy grow with the share of reasoning it has seen?
2. **Overthinking:** how often does a model hold a correct answer partway through and then end with a wrong one, compared with the reverse (a late fix)?
3. **Did GRPO change this?** SFT vs GRPO on the same items.
4. **Descriptive audit:** accuracy vs length for every model and benchmark we have, with difficulty controlled as far as the existing outputs allow.

## Method

### Part A — length audit of existing outputs (CPU only)

All existing evaluation outputs: Instruct, SFT, GRPO (`grpo_s42`, checkpoints 50 and 100) and RL-only (`rlonly_s42`) on GeoQA+, MathVista, MMMU and MathVision. Every row already records its answer length (`n_new_tokens`) and whether it hit the 1,024-token limit.

- Length distributions and truncation per model and benchmark; accuracy by length quartile (as in E4.2), and the reasoning part separately from the caption for tagged models.
- **Difficulty control.** Each item gets a difficulty from the *other* models' results (leave-one-out share of models that got it right), and accuracy vs length is reported within difficulty bins.
- **Within-item comparison.** For each pair of models, take the items where exactly one is correct. A sign test checks whether the correct answer is the shorter one more often than not. This holds the item fixed and asks whether, on the same problem, the longer answer tends to be the wrong one.

No new generation and no decision rule here: Part A is descriptive.

### Part B — early-answer probe (GPU, about 1 h, no training)

The standard method for testing whether reasoning is used is early answering (Lanham et al., 2023, "Measuring faithfulness in chain-of-thought reasoning"). Take each model's **own existing greedy test answer** on GeoQA+, keep its SUMMARY and CAPTION, cut its REASONING after a fraction *f* of its tokens, close the block and open `<CONCLUSION>`, then let the model write only the conclusion (greedy, up to 32 tokens). The answer is scored with the same strict scorer as the evaluation.

- **Fractions:** *f* = 0, 25, 50, 75, 100%. At 0% the model answers from the question and its caption only, without reasoning; at 100% it sees all its reasoning, which checks that the probe reproduces the original answer.
- **Models:** SFT and GRPO (`grpo_s42`). Both write the four-tag format. Instruct and RL-only write free text, so a cut-and-force probe is not comparable for them; they appear in Part A only.
- **Items:** the 400 GeoQA+ test items (225 diagrams), the primary benchmark of E4.2–E4.4. Optional extension: the MathVista multiple-choice geometry items with the same harness.
- **Cuts** are made at token boundaries and moved back to the last whitespace, so no word is split.
- **Cost:** 400 items × 5 fractions × 2 models = 4,000 short generations. Each is a full prompt prefill plus up to 32 tokens, run with the batched harness (batch 16), so about 25–30 minutes per model.

**Probe validity check (before analysis).** At *f* = 100% the forced answer must match the model's original final answer on ≥ 95% of items. If it does not, the probe changes what the model would say, and Part B is reported as invalid.

### Part C — within-item sampling (optional, about 4 h per model)

Sample 4–8 answers per item at temperature 1.0 and ask whether, **for the same item and model**, the longer samples are less often correct. This is the cleanest control for difficulty, but it is the most expensive part. It is run only if Parts A and B leave the main question open and there is time.

## Pre-registered decision rule (fixed before Part B is run)

Per model, on the 400 GeoQA+ items: acc(*f*) is the accuracy of the forced answer at fraction *f*, and acc(final) the accuracy of the original answer. Comparisons are paired over items, with 95% CIs by bootstrap over diagrams and exact McNemar tests.

**Primary endpoint per model: the last quarter of the reasoning.** Δ_tail = acc(final) − acc(75%).

| Verdict | Condition |
| --- | --- |
| Overthinking: the end of the reasoning hurts | Δ_tail CI upper < 0 (the model was more often right before its last quarter) |
| Reasoning used to the end | Δ_tail CI lower > 0 |
| Redundant tail | Δ_tail CI contains 0, and the CI excludes a 3-point gain (upper bound < +3) |
| Inconclusive | Δ_tail CI contains 0 but its upper bound ≥ +3 |

**Secondary (CIs, not tested):**

- the accuracy curve acc(0 / 25 / 50 / 75 / 100%) per model, also against absolute reasoning tokens;
- "reasoning gain" acc(final) − acc(0%) per model, i.e. how much the written reasoning adds at all;
- **abandoned correct answers:** forced answer correct at 50% *and* 75%, final answer wrong, against **late fixes** (wrong at 50% and 75%, final right); per model, and GRPO vs SFT paired;
- GRPO − SFT difference in Δ_tail and in the abandoned-correct rate;
- Part A tables and the within-item sign tests.

**Interpretation guard.** On 4-option items a forced guess is right about 25% of the time. acc(0%) shows how far above chance the model gets from the caption alone, so a flat curve near acc(0%) means "reasoning not used", not "reasoning redundant".

**Power.** With 400 items, the detectable paired difference is about 7 points when about a quarter of items flip (E4.2). Between neighbouring fractions of the same model far fewer items flip, so smaller effects should be detectable; the probe's flip rate sets this.

## Reuse of earlier work

| Component | Reused? | Notes |
| --- | --- | --- |
| Existing eval outputs (all models, four benchmarks) | **Yes**: Part A, and the answers Part B cuts | No re-evaluation |
| GeoQA+ test split, labels, strict scorer (`common/rewards.py`) | **Yes, unchanged** | Probe answers scored exactly as in E4.2 |
| Batched generation (`common/batched_generate.py`) | **Yes, extended** | One optional per-example `assistant_prefix` that is appended after the chat template's generation prompt; existing calls unchanged |
| Model loading (`E4_2_eval.load_model`), batch sizes | **Yes** | Same adapter and image cap as the evaluations |
| Statistics (`common/stats.py`), bootstrap over diagrams, McNemar | **Yes** | |
| Report helpers (`E4_2_report.py`) | **Yes** | New `E4_5_report.py` built on them |
| GRPO training code | **Not used** | E4.5 trains nothing |

**Where reuse does not fit, and why:**

- **Instruct and RL-only are not in the probe.** They write no REASONING / CONCLUSION blocks, so there is no clean place to cut and force an answer. A free-text variant would change the prompt format between models and the comparison would no longer be like-for-like.
- **Answer length in RL training logs is not used for the verdict.** Training completions are sampled at temperature 1.0 on the RL split, not the test items; they are reported only as context.

## Tasks

1. **Part A** (CPU): `E4_5_overthinking.py audit` writes the length tables, difficulty-binned accuracy and within-item sign tests from existing outputs.
2. **Probe code:** `assistant_prefix` in `generate_batched`; `E4_5_overthinking.py probe --tag sft|grpo_s42` builds the cut answers and runs them. Unit tests for cutting (token boundaries, whitespace snap, *f* = 0 and 100%) and for prefix handling; CPU end-to-end test with a tiny model. Smoke test on the L4 (20 items, all fractions): *f* = 100% reproduces the original answer on ≥ 19/20, and forced conclusions are readable.
   - *Code done (2026-12-03):* `common/overthinking.py`, `E4_5_overthinking.py` (`audit`, `probe`, `probe-summary`), `assistant_prefix` in `common/batched_generate.py`; `tests/test_overthinking.py` (141 tests pass in total); CPU end-to-end test with a tiny random Qwen2.5-VL: every probe prompt carries the cut answer and ends at `<CONCLUSION>`, unclosed answers are skipped, resume works, and the validity check fails as it should on a random model. Difficulty bins: hard = none of the other main models right, easy = all, medium = some.

     ```bash
     python E4_5_overthinking.py audit --set output_root=$OUT                              # Part A (CPU)
     python E4_5_overthinking.py probe --tag sft --limit 20 --set output_root=$OUT         # smoke test
     python E4_5_overthinking.py probe --tag sft --set output_root=$OUT                    # full, ≈ 30 min
     python E4_5_overthinking.py probe --tag grpo_s42 --set output_root=$OUT               # full, ≈ 30 min
     ```
3. **Probe runs:** SFT and GRPO on the 400 GeoQA+ items (about 1 h in total), then the validity check.
3a. *Result (2026-12-03):* both probes valid (f = 100% reproduces 400/400 SFT and 392/400 GRPO answers). **Verdict, both models: reasoning used to the end** (Δ_tail SFT +7.8 [+1.7, +13.7], p = 0.007; GRPO +13.8 [+8.7, +19.0], p < 0.001). Abandoned correct answers SFT 39 vs GRPO 16 (−5.8 pts [−9.2, −2.4]); late fixes 66 vs 69. Write-up: `docs/E4_5_OVERTHINKING.md`.
4. **Report:** `E4_5_report.py` (verdict per the rule above, figures: accuracy vs reasoning fraction and vs tokens for both models), write-up `docs/E4_5_OVERTHINKING.md`, README row and progress log.
5. *(Optional)* **Part C** and the MathVista extension, if time allows.

## Risks

| Risk | Sign | Response |
| --- | --- | --- |
| Probe changes the model's answer even at 100% | validity check < 95% agreement | Report Part B as invalid; keep Part A |
| Forced conclusions unreadable (model keeps reasoning inside CONCLUSION) | high no-answer rate at small *f* | Count unreadable as wrong (as in evaluation) and report the no-answer rate per fraction |
| Cutting mid-equation produces nonsense context | erratic curve between neighbouring fractions | Whitespace snap; report the curve with CIs; look at examples |
| Difficulty confounds Part A | — | Part A is descriptive; the verdict rests on Part B, which holds item and model fixed |
| Time | — | Part B needs about 1 h of GPU time; Part C only if time allows |
