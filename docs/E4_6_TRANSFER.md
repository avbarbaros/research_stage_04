# E4.6 — Out-of-domain transfer: how far does GeoQA+ RL carry?

Stage 4 (RL post-training), experiment E4.6 · Qwen2.5-VL-7B-Instruct · single NVIDIA L4 (Colab) · no training; evaluation of the E4.1–E4.3 models · as of 2026-12-04

## Summary

**Question.** GRPO was trained only on GeoQA+ geometry multiple-choice problems (E4.2). It improved held-out GeoQA+ by +5.2 points and did no measurable harm on MathVista, MMMU and MathVision. Those three benchmarks mix many domains, so they could hide a gain on nearby tasks or a cost on distant ones. E4.6 measures transfer along a ladder of increasing distance from the training data:

- **near:** Geometry3K, geometry from another source with free-form numeric answers;
- **mid:** ChartQA, visual math on charts;
- **mid–far:** AI2D, science diagrams;
- **far:** POPE, object hallucination on natural photos.

MathVista is also split by task and by source dataset, using outputs that already existed.

**Pre-registered verdicts** (primary contrast Δ = GRPO − SFT, decision rule fixed before any run, `docs/E4_6_PLAN.md`):

| Rung | n | Instruct | SFT | SFT + GRPO | Δ GRPO − SFT [95% CI] | McNemar p | Verdict |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Near: Geometry3K | 598 | 40.1% | 40.1% | 36.1% | **−4.0 [−7.5, −0.5]** | 0.034 | **Negative transfer** |
| Mid: ChartQA | 300 | 87.7% | 86.7% | 87.3% | +0.7 [−2.0, +3.3] | 0.81 | No detectable change (drops > 2.0 pts ruled out) |
| Mid–far: AI2D | 300 | 74.3% | 78.7% | 80.7% | +2.0 [−2.0, +6.0] | 0.42 | No detectable change (drops > 2.0 pts ruled out) |
| Far: POPE | 300 | 82.3% | 83.3% | 83.3% | 0.0 [−2.0, +2.0] | 1.0 | No detectable change (drops > 2.0 pts ruled out) |

![Transfer ladder](figures/e4_6/fig_ladder.png)

- **The RL gain does not carry to new geometry, and on free-form Geometry3K it costs about 4 points.**
  - SFT and Instruct score exactly the same on Geometry3K (240/598 each), so the loss comes from the RL stage.
  - GRPO also ends up below the base model: −4.0 [−8.0, 0.0] against Instruct, p = 0.058.
- **The loss is not a scoring artefact.**
  - No answer was unreadable, and no item flipped because of answer extraction.
  - Near misses (1–5% off) are rare and equal across models (10 for GRPO, 11 for SFT).
  - With a 5% tolerance the loss is unchanged: −4.2 [−7.7, −0.7].
  - It is the same for integer answers and for surds and fractions (−4.0 and −3.9).
- **On MathVista, GRPO's geometry gain is confined to GeoQA-style problems.** On MathVista's geometry items, GRPO − SFT by source dataset (post hoc, small subsets):
  - GeoQA+ +11.3;
  - UniGeo +6.5 (UniGeo's calculation problems come from GeoQA);
  - Geometry3K, as multiple choice, 0.0;
  - GEOS −4.5.

  None of these four is significant on its own.
- **No cost further out.**
  - On ChartQA, AI2D and POPE, drops larger than 2 points are ruled out.
  - RL did not make the model answer "yes" more often on POPE: the yes-ratio is 38.0% for GRPO and 38.7% for SFT, against 50% true.
  - On AI2D, GRPO is +6.3 [+2.0, +10.3] above Instruct. Most of that comes from SFT (+4.3, not significant), and AI2D's training split is part of the SFT data.
- **One seed, one RL run.** Like E4.2 and E4.3, this is pilot evidence. The Geometry3K loss (−4.0) is below the effect the design could reliably detect (±5.0). It is significant because it was the single pre-registered primary endpoint, but the margin is small.

## 1. Design

### 1.1 Benchmarks

| Rung | Benchmark (HF id, split) | Items | What it tests | In SFT data? | In RL data? |
| --- | --- | ---: | --- | --- | --- |
| Near | Geometry3K (`hiyouga/geometry3k`, test) | 598 of 601 | Geometry from another source; **free-form numeric answers** | No | No |
| Mid | ChartQA (`HuggingFaceM4/ChartQA`, test) | 300 | Reading and computing values from charts | Yes (train split) | No |
| Mid–far | AI2D (`lmms-lab-encoder/ai2d`, test) | 300 | Science-diagram understanding, multiple choice, little math | Yes (train split) | No |
| Far | POPE (`lmms-lab-encoder/POPE`, test) | 300 | Object hallucination on COCO photos, yes/no | No | No |
| Free | MathVista testmini, by task and source (existing outputs) | 1,000 | Mixed | Partly | GeoQA+-sourced items only |

Item selection:

- **Geometry3K:** the 3 non-numeric answers are dropped. Surds, fractions, mixed numbers and π are converted to numbers.
- **ChartQA:** a seed-42 sample, 150 human-written and 150 machine-generated questions.
- **POPE:** 100 questions each from the random, popular and adversarial splits, on 230 images.

### 1.2 Models, prompts and scoring

| Item | Value |
| --- | --- |
| Models | Instruct; SFT (E4.1 adapter); SFT + GRPO (`grpo_s42`, E4.2). RL-only (E4.3) only in the MathVista split; it was not run on the four new benchmarks |
| Generation | Same harness as E4.2 (`E4_2_eval.py`): greedy, ≤ 1,024 new tokens, same image cap, batched |
| Prompts | Question as given, plus one neutral hint line: "a number or a numeric expression" (Geometry3K), "a number or a short phrase" (ChartQA), "yes or no" (POPE); options as `A. …` lines (AI2D). Same prompt for every model |
| Scoring | Same lenient rule for every model: answer from the `<CONCLUSION>` block if present, otherwise from the free text. Geometry3K: within 1% relative. ChartQA: relaxed accuracy (numbers within 5%, else normalised match). AI2D: letter or option text. POPE: yes/no |
| Statistics | Paired over items; 95% bootstrap CIs (POPE: resampling images); exact McNemar tests |

The scorers were unit-tested on real answer formats, and a 20-item smoke test per benchmark was run before the full runs. That smoke test found one scorer bug, which was fixed before the full runs: ChartQA fractions such as `25/24` had been read as 24.

### 1.3 Decision rule (fixed before any E4.6 evaluation)

**Near rung (Geometry3K), primary endpoint**, with the E4.2 thresholds:

| Verdict | Condition |
| --- | --- |
| RL gain transfers to new geometry | Δ ≥ +3 pts, CI lower > 0, McNemar p < 0.05 |
| Positive but below threshold | CI lower > 0, but Δ < +3 or p ≥ 0.05 |
| No measurable transfer | CI contains 0 |
| Negative transfer | CI upper < 0 |

**ChartQA, AI2D, POPE**, using the E4.2 guardrail wording:

| Verdict | Condition |
| --- | --- |
| Transfer gain | CI lower > 0 |
| Confirmed cost | CI upper < 0 |
| No detectable change | CI contains 0; reported as "drops larger than \|CI lower\| ruled out" |

## 2. Results

### 2.1 Transfer ladder

| Rung | Δ GRPO − SFT | Detectable (±2.8 SE) | SFT − Instruct | GRPO − Instruct |
| --- | --- | ---: | --- | --- |
| Geometry3K | **−4.0 [−7.5, −0.5]** (47 gained, 71 lost) | ±5.0 | 0.0 [−3.8, +3.8] | −4.0 [−8.0, 0.0], p = 0.058 |
| ChartQA | +0.7 [−2.0, +3.3] | ±3.9 | −1.0 [−4.0, +2.0] | −0.3 [−3.3, +2.7] |
| AI2D | +2.0 [−2.0, +6.0] | ±5.8 | +4.3 [−0.3, +9.3] | **+6.3 [+2.0, +10.3]**, p = 0.005 |
| POPE | 0.0 [−2.0, +2.0] | ±2.9 | +1.0 [−1.7, +3.8] | +1.0 [−1.7, +3.7] |

The shape along the ladder is the opposite of the usual expectation that transfer fades with distance. Geometry3K, the nearest rung, has the only significant change, and it is a loss. The three farther rungs show no change.

### 2.2 POPE detail

| Model | Accuracy | F1 | Precision | Recall | Yes-ratio (50% true) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instruct | 82.3% | 79.7 | 97.2 | 67.5 | 35.7% |
| SFT | 83.3% | 81.5 | 94.8 | 71.4 | 38.7% |
| SFT + GRPO | 83.3% | 81.3 | 95.6 | 70.8 | 38.0% |

All three models lean towards "no": they rarely claim an object that is absent (precision 95–97%), and they miss about 30% of objects that are present. Neither SFT nor RL changed this.

### 2.3 Process

| Benchmark | Mean tokens: Instruct / SFT / GRPO | Hit 1,024 limit | No answer | Four tags (SFT, GRPO) |
| --- | --- | ---: | ---: | ---: |
| Geometry3K | 320 / 349 / 321 | ≤ 0.5% | 0% | ≥ 99% |
| ChartQA | 4 / 210 / 205 | 0% | 0% | 100% |
| AI2D | 124 / 216 / 211 | 0% | ≤ 0.3% | 100% |
| POPE | 3 / 153 / 147 | 0% | 0% | 100% |

- **Instruct follows the answer hint literally.** On ChartQA and POPE it answers directly in 3–4 tokens. The Instruct comparisons on those two benchmarks therefore set direct answering against reasoning first. Accuracy is the same either way.
- **GRPO writes slightly less than SFT** on every benchmark (−2 to −8%), consistent with E4.5. Truncation and unreadable answers are negligible for all models, so the accuracy differences are about answer content.

## 3. What is behind the Geometry3K loss

These analyses are exploratory and were not part of the decision rule. Only the 5% tolerance check was planned in advance.

### 3.1 Not rounding, not answer form

| Model | Right (≤ 1%) | Near miss (1–5%) | Wrong value | No answer |
| --- | ---: | ---: | ---: | ---: |
| Instruct | 240 | 6 | 352 | 0 |
| SFT | 240 | 11 | 347 | 0 |
| SFT + GRPO | 216 | 10 | 372 | 0 |

| GRPO − SFT | n | SFT | GRPO | Δ [95% CI] | McNemar p |
| --- | ---: | ---: | ---: | --- | ---: |
| 5% tolerance (planned sensitivity check) | 598 | 42.0% | 37.8% | −4.2 [−7.7, −0.7] | 0.029 |
| Integer ground truth | 420 | 41.4% | 37.4% | −4.0 [−8.3, +0.2] | 0.086 |
| Non-integer ground truth (surds, fractions, π) | 178 | 37.1% | 33.1% | −3.9 [−10.1, +2.2] | 0.28 |

GRPO's extra errors are plainly wrong values, not answers that are almost right. The loss has the same size for integer and for non-integer answers.

### 3.2 Same source, different answer format

MathVista's "geometry problem solving" items come from four source datasets and are mostly multiple choice. This split was added **after** the Geometry3K result was seen, to test one explanation: GRPO learned to lean on the answer options (E4.5 found that GRPO often picks the "closest option"), and free-form Geometry3K has none.

| MathVista geometry items, by source | n | Instruct | SFT | SFT + GRPO | RL-only | GRPO − SFT [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| GeoQA+ (the RL training source) | 62 | 41.9% | 43.5% | 54.8% | 41.9% | +11.3 [−1.6, +24.2] |
| UniGeo (calculation problems from GeoQA) | 62 | 69.4% | 69.4% | 75.8% | 71.0% | +6.5 [−4.8, +17.7] |
| Geometry3K (multiple choice) | 62 | 53.2% | 51.6% | 51.6% | 56.5% | 0.0 [−9.7, +9.7] |
| GEOS | 22 | 45.5% | 36.4% | 31.8% | 36.4% | −4.5 [−18.2, +9.1] |
| *Geometry3K rung (free-form, §2.1)* | *598* | *40.1%* | *40.1%* | *36.1%* | – | *−4.0 [−7.5, −0.5]* |

GRPO gains on the two GeoQA-family sources and not on the others. If the free-form format alone caused the loss, GRPO should gain on the multiple-choice Geometry3K items. It shows 0.0. The subsets are small (CI ±9.7 points), so this does not rule the format explanation out, but it points the other way: what RL learned is tied to the GeoQA family of problems more than to geometry in general.

### 3.3 What the lost items look like

A random sample of 12 of the 71 items that SFT got right and GRPO got wrong was read by hand. All 12 are genuine reasoning errors; the extracted answer is what the reasoning concludes, except in one case.

| Error type | Examples |
| --- | --- |
| Wrong geometric relation, stated confidently | arc = 2 × the polygon's interior angle; diameter = sum of two chords; an invented "consecutive angles" rule for angles at a rectangle's diagonals; CF = ½·CD for an angle bisector |
| Diagram misread | four angles summed as a triangle; the radius used as the square's diagonal; a value read off the figure and then "derived" from itself |
| Arithmetic made to fit | 180° − 123° − 90° written as 6° (it is −33°; the given angles cannot be in one triangle) |
| Correct reasoning, wrong conclusion | reasoning reaches 17π, conclusion says 27.32 (17π ≈ 53.4) |

What these share is that no answer is checked. With answer options present, several of these would have been flagged or rescued by "closest option" matching. This fits E4.5, but the sample is one-sided: SFT makes the same kinds of errors on the 47 items GRPO wins. The sample shows what GRPO's extra errors look like, not that they are a new kind of error.

## 4. MathVista by task (Part A, existing outputs)

Exploratory: MathVista's own task labels, no multiplicity correction.

| Task | n | Instruct | SFT | SFT + GRPO | RL-only | GRPO − SFT | GRPO − Instruct | RL-only − Instruct |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Geometry problem solving | 208 | 53.8% | 52.9% | 57.7% | 54.3% | +4.8 [−1.4, +11.1] | +3.8 [−2.4, +10.1] | +0.5 [−4.8, +5.3] |
| Figure QA | 269 | 62.5% | 69.9% | 68.4% | 61.3% | −1.5 [−6.3, +3.3] | +5.9 [0.0, +11.9] | −1.1 [−3.7, +1.5] |
| Math word problem | 186 | 76.9% | 71.5% | 72.6% | 78.0% | +1.1 [−4.8, +7.0] | −4.3 [−10.8, +2.2] | +1.1 [−1.6, +3.8] |
| Textbook QA | 158 | 70.3% | 64.6% | 63.3% | 68.4% | −1.3 [−6.3, +3.8] | **−7.0 [−12.7, −1.3]** | −1.9 [−5.7, +1.3] |
| Visual QA | 179 | 44.7% | 44.1% | 52.5% | 47.5% | **+8.4 [+3.4, +13.4]** | **+7.8 [+1.7, +14.0]** | **+2.8 [+0.6, +5.6]** |

- **Visual QA is the largest RL gain outside GeoQA+.** GRPO − SFT is +8.4 points, and RL-only − Instruct is also positive. This is far from geometry, and it is a post hoc subset among many. Whether it survives the readability split (only items where both models' answers were readable) is not yet checked. `E4_6_report.py` now reports that split for Part A.
- **The textbook QA and figure QA differences against Instruct come from SFT, not RL.** SFT − Instruct is −5.7 on textbook QA and +7.4 on figure QA. GRPO − SFT is small on both.

## 5. Interpretation

1. **RL on GeoQA+ learned something narrow.** The in-domain gain (+5.2 on GeoQA+ test, E4.2) reappears on GeoQA-family items in MathVista, but not on geometry from other sources. On a large free-form geometry set it turns into a loss. The pre-registered answer to "does the RL gain carry to new geometry?" is no.
2. **The loss comes from RL, and GRPO ends up below the base model.** SFT changed nothing on Geometry3K (exactly 240 vs 240 right). GRPO is 4 points below both SFT and Instruct.
3. **Distance did not predict cost.** Charts, science diagrams and natural-image hallucination are unchanged, with drops larger than 2 points ruled out. The cost appears where the task looks most similar to the training data but differs in source and answer format.
4. **The mechanism is not settled.** Rounding, answer form and extraction are excluded. Two explanations remain:
   - GRPO relies on answer options (the E4.5 "closest option" behaviour);
   - GRPO is fitted to the GeoQA problem style (fixed templates, typical diagram conventions).

   The MathVista source split leans towards the second, but its subsets are too small to decide.

## 6. Limitations

- **One RL seed.** The Geometry3K loss is the size of a single-seed difference (−4.0, below the ±5.0 detectable effect). The verdict follows the pre-registered rule, but a second seed could move it into "no measurable transfer".
- **The source split and the error reading were added after the result.** They are explanations to test, not findings.
- **MathVista subsets are small** (22–62 items per source) and many subsets are compared without correction.
- **Instruct answers ChartQA and POPE directly** (3–4 tokens), so its comparisons on those two mix model differences with answer style.
- **RL-only was not run on the four new benchmarks.** Whether RL without SFT shows the same Geometry3K loss is unknown.
- **The Geometry3K rung tests free-form answers only.** The multiple-choice version of the same 598 items was not run, which would separate source from format directly.

## 7. Consequences for the next experiments

- **E4.7 (quality-aware RL data selection):** narrow transfer is a data problem as much as a quality problem. Candidate changes:
  - mix sources (e.g. Geometry3K train, UniGeo) and free-form numeric items into the RL pool, not only GeoQA+ multiple choice;
  - keep the E4.5 "closest option" filter.
- **Geometry3K should become a standing guardrail** for every later RL run. It is the only benchmark so far on which RL showed a cost.
- **A cheap disambiguation test,** if time allows: evaluate SFT and GRPO on the same 598 Geometry3K items with their four options (about 1 h per model). A gain there with a loss on free-form would establish option dependence. A loss on both would point to source specificity.

## 8. Reproduce

```bash
OUT=/content/drive/MyDrive/MMRM/research_stage_04/outputs
B=geometry3k,chartqa,ai2d,pope
SFT=$OUT/e4_1/e4_1_sft_baseline_20261127_191312/adapter_final
python -m pytest -q tests/test_transfer_scoring.py tests/test_e4_6_verdict.py
python E4_6_report.py --part-a --set output_root=$OUT                                     # Part A, CPU
python E4_2_eval.py --adapter $SFT --tag sft --benchmarks $B --set output_root=$OUT       # about 1.9 h (L4)
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/adapter_final --tag grpo_s42 --benchmarks $B --set output_root=$OUT
python E4_2_eval.py --adapter none --tag instruct --benchmarks $B --set output_root=$OUT   # about 2 h (L4)
python E4_6_report.py --set output_root=$OUT                                              # verdict, figure
```

Outputs:

- `$OUT/e4_2/eval/<tag>/eval_<benchmark>.jsonl`, the same folders as E4.2;
- `$OUT/e4_6/report/`: `verdict.md`, `summary.json`, `part_a.md`, `part_a.json`, `fig_ladder.png`.

Code:

- Loaders: `common/dataset_loaders.py` (`load_geometry3k`, `load_chartqa`, `load_ai2d`, `load_pope`).
- Scorers: `common/scoring_logic.py`, including the numeric-expression parser for surds, fractions, mixed numbers and π.
- Benchmark keys in `E4_2_eval.py`.
- `E4_6_report.py`: verdicts, Geometry3K diagnostics, MathVista by task and source, readability split.

Plan and decision rule: `docs/E4_6_PLAN.md`.
