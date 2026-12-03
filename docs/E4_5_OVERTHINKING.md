# E4.5 — Overthinking audit: accuracy vs reasoning length

Stage 4 (RL post-training), experiment E4.5 · Qwen2.5-VL-7B-Instruct · single NVIDIA L4 (Colab) · no training; analysis of the E4.1–E4.3 models · as of 2026-12-03

## Summary

**Question.** Do the models write more reasoning than they need, and do they talk themselves out of correct answers ("overthinking")? E4.2 found that GRPO made answers shorter *and* more accurate, and in every model longer answers are less often correct. E4.5 asks whether the written reasoning is actually used. It also asks whether GRPO's shortening removed redundant reasoning or needed reasoning.

**Method.** The main test is an **early-answer probe** (Lanham et al., 2023). Each model's own greedy answer to a GeoQA+ test item is cut after 0, 25, 50, 75 or 100% of its reasoning tokens, and the model is forced to write its conclusion at that point. The probe reproduces the original answers when nothing is cut (100% of items for SFT, 98% for GRPO), so it is valid. A length audit of all existing outputs (four models, four benchmarks) adds descriptive context.

**Pre-registered verdict (both models): reasoning used to the end. There is no overthinking on average.** The decision rule was fixed before the probe was run (`docs/E4_5_PLAN.md`).

| GeoQA+ test, 400 items (225 diagrams) | Accuracy with 75% of its reasoning | Final answer | Δ_tail [95% CI] | McNemar p |
| --- | ---: | ---: | --- | ---: |
| SFT | 63.7% | 71.5% | **+7.8 [+1.7, +13.7]** | 0.007 |
| SFT + GRPO | 63.0% | 76.8% | **+13.8 [+8.7, +19.0]** | < 0.001 |

![Early-answer probe](figures/e4_5/fig_probe_curve.png)

- **The last quarter of the reasoning carries the gain.** Accuracy is nearly flat from 25% to 75% of the reasoning (SFT 61 → 64%, GRPO 63 → 63%), then rises sharply over the final quarter, which is where the models do the decisive computation. If a model were overthinking, it would already have its answer before this point and the extra reasoning would add nothing or hurt; the opposite happens.
- **GRPO talks itself out of correct answers less often.**
  - An *abandoned correct* answer is one where the forced answer is right at both 50% and 75% but the final answer is wrong. This happens on 39 items for SFT but only 16 for GRPO: −5.8 points [−9.2, −2.4], paired over items.
  - *Late fixes* (wrong at 50% and 75%, final right) are unchanged: 66 vs 69 items.
  - This drop (−5.8 points) is about the size of GRPO's accuracy gain over SFT (+5.2 points in E4.2). This is a descriptive match, not a formal decomposition of the gain.
- **GRPO decides earlier.**
  - Before any reasoning (0%, after its summary and caption only), GRPO's forced answer is already its final answer on 72% of items, against 52% for SFT. It is also right more often at that point: 61.3% vs 54.5%.
  - Where GRPO's reasoning changes the answer, the change is strongly positive: 69 late fixes against 16 abandoned. For SFT it is 66 against 39.
  - GRPO's reasoning is 25% shorter (158 vs 211 tokens), and none of the probe evidence suggests the removed part was needed.
- **The length audit does not show that long answers cause errors.** Longer answers are less often right within every model. But once each answer's length is compared with its own model's typical length, models that write in the same style show no consistent link between length and errors (§3.1). Untagged models (Instruct, RL-only) hit the 1,024-token limit far more often (up to 9% on MathVision), and that is a real cost.
- **One seed per model, GeoQA+ only for the probe.** This is pilot evidence, like E4.2 and E4.3.

## 1. Design

### 1.1 Early-answer probe (primary)

For each of the 400 GeoQA+ test items, the model's **own existing greedy answer** from the E4.2 evaluation is split at its `<REASONING>` block. The summary and caption are kept. The reasoning is cut after a fraction *f* of its tokens; the cut is moved back to the last whitespace so no word is split. The block is closed, `<CONCLUSION>` is opened, and the same model writes only the conclusion (greedy, up to 32 tokens). The answer is scored with the strict E4.2 scorer.

| Item | Value |
| --- | --- |
| Models | SFT (E4.1 adapter) and SFT + GRPO (`grpo_s42`). Instruct and RL-only write no tagged blocks, so there is no clean place to cut them |
| Fractions | 0, 25, 50, 75, 100% of reasoning tokens. At 0% only the summary and caption are kept; 100% is the validity check |
| Items | 400 GeoQA+ test items on 225 diagrams (diagram-disjoint from RL training) |
| Generation | 4,000 forced conclusions, batched (batch 16), same image cap and adapter loading as the evaluations; about 30 minutes per model |
| Statistics | paired over items; 95% CIs by bootstrap over diagrams; exact McNemar tests |

**Validity check (passed).** When nothing is cut (100%), the forced answer matched the original final answer on 400/400 items for SFT and 392/400 for GRPO (≥ 95% required). Unreadable forced answers were rare (≤ 3.8%, highest at 0% for SFT).

**Decision rule** (fixed before the probe was run). The endpoint is Δ_tail = acc(final) − acc(75%):

| Verdict | Condition |
| --- | --- |
| Overthinking | CI upper bound < 0 |
| Reasoning used to the end | CI lower bound > 0 |
| Redundant tail | CI contains 0 and upper bound < +3 points |
| Inconclusive | CI contains 0 and upper bound ≥ +3 points |

### 1.2 Length audit (descriptive)

The audit covers every existing evaluation output: Instruct, SFT, SFT + GRPO (and its checkpoints at steps 50 and 100) and RL-only, on GeoQA+ (400), MathVista (1,000), MMMU (300) and MathVision (300). All answers are greedy, with at most 1,024 new tokens. It reports:

- length and truncation;
- accuracy by length quartile;
- accuracy by length within difficulty groups (hard = none of the other main models right on the item, easy = all of them, medium = some);
- a within-item test: on items where exactly one of two models is right, is the right answer the shorter one, relative to each model's median length?

## 2. Results: early-answer probe

| Accuracy with this much of its own reasoning | 0% | 25% | 50% | 75% | 100% (forced) | Final (original) | Mean reasoning tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 54.5% | 61.3% | 61.3% | 63.7% | 71.5% | 71.5% | 211 |
| SFT + GRPO | 61.3% | 62.5% | 62.0% | 63.0% | 76.5% | 76.8% | 158 |

| Change in accuracy (pts) [95% CI] | 0 → 25% | 25 → 50% | 50 → 75% | 75% → final | Reasoning gain (final − 0%) |
| --- | --- | --- | --- | --- | --- |
| SFT | +6.8 [+3.2, +10.6] | 0.0 [−3.0, +3.0] | +2.5 [−0.8, +6.0] | **+7.8 [+1.7, +13.7]** | +17.0 [+10.2, +23.8] |
| SFT + GRPO | +1.2 [−1.0, +3.7] | −0.5 [−2.5, +1.5] | +1.0 [−1.3, +3.4] | **+13.8 [+8.7, +19.0]** | +15.5 [+10.3, +20.9] |

| Forced answer = final answer | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 52% | 57% | 57% | 61% | 100% |
| SFT + GRPO | 72% | 73% | 72% | 73% | 98% |

| Items (of 400) | Abandoned correct: right at 50% and 75%, final wrong | Late fix: wrong at 50% and 75%, final right | McNemar p | Right at any cut, final wrong |
| --- | ---: | ---: | ---: | ---: |
| SFT | 39 | 66 | 0.011 | 62 |
| SFT + GRPO | 16 | 69 | < 0.001 | 24 |

GRPO − SFT, paired over the 400 items with bootstrap over diagrams:

| Measure | GRPO − SFT (pts) [95% CI] |
| --- | --- |
| Δ_tail | +6.0 [0.0, +12.0] |
| Abandoned-correct rate | **−5.8 [−9.2, −2.4]** |
| Late-fix rate | +0.8 [−3.6, +5.1] |

What the curves show:

1. **Both models use their reasoning, and mostly at the end.**
   - The written reasoning adds 15–17 points over answering straight after the caption.
   - SFT gains in two places: the first quarter (+6.8, where it typically restates the givens) and the last quarter (+7.8).
   - GRPO gains almost only in the last quarter (+13.8).
   - Neither model gets worse anywhere along its reasoning, which is what overthinking would look like.
2. **GRPO's reasoning is more decisive and less often derails.**
   - GRPO's forced answer at 0% already matches its final answer on 72% of items, and stays at that level until the last quarter. For the rest, the final computation switches the answer, mostly to the right one (69 late fixes vs 16 abandoned).
   - SFT's answer drifts more over the reasoning (52 → 61% agreement), and its reasoning ends on a wrong answer after a right forced answer more than twice as often (39 vs 16 items).
3. **Shorter is not the same as truncated.** GRPO reaches higher accuracy with 25% fewer reasoning tokens (curve against absolute tokens in the middle panel). The tokens it dropped were not ones its own final step depended on. That would show as a low acc(75%) relative to SFT, and it does not (63.0 vs 63.7%).

**How abandoned answers go wrong** (`examples.md`, 8 cases per model). In 14 of the 16 cases shown, the forced answer was the same right letter at every cut from 0% to 75%, so the model's first answer, from the diagram and question, was right and the final computation overturned it. The typical causes:

- **A wrong fact asserted mid-reasoning,** e.g. taking ∠1 and ∠2 as corresponding (equal) angles, while the labelled answer is a different value, so another relation was needed.
- **An arithmetic or theorem slip** in the last step.
- **A computed value that is not among the options,** followed by an arbitrary pick: "However, the options do not match … the closest option is …". This occurs in 4 of the 16 cases shown (1 SFT, 3 GRPO).

In this sense, the only overthinking left is reasoning that breaks down and is then forced to pick an option, not extra reasoning written after the answer was already found.

## 3. Results: length audit

### 3.1 Length, truncation and accuracy (greedy answers)

| Benchmark | Model | Accuracy | Mean tokens | Reasoning tokens (est.) | Hit 1,024 limit | Acc. by length quartile, short → long |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| GeoQA+ | Instruct | 69.5% | 481 | – | 1.8% | 88 / 74 / 67 / 49 |
| | SFT | 71.5% | 355 | 186 | 0.0% | 80 / 78 / 69 / 58 |
| | SFT + GRPO | 76.8% | 307 | 139 | 0.0% | 89 / 80 / 73 / 65 |
| | RL-only | 72.0% | 478 | – | 3.2% | 86 / 75 / 70 / 57 |
| MathVista | Instruct | 61.4% | 187 | – | 0.7% | 65 / 56 / 70 / 55 |
| | SFT | 61.2% | 259 | 120 | 0.2% | 63 / 70 / 59 / 53 |
| | SFT + GRPO | 63.3% | 240 | 101 | 0.1% | 65 / 70 / 68 / 51 |
| | RL-only | 61.6% | 189 | – | 1.1% | 63 / 57 / 71 / 54 |
| MMMU | Instruct | 51.0% | 357 | – | 3.7% | 68 / 53 / 53 / 29 |
| | SFT | 50.7% | 336 | 186 | 1.0% | 60 / 59 / 45 / 38 |
| | SFT + GRPO | 50.7% | 290 | 140 | 0.0% | 64 / 47 / 50 / 41 |
| | RL-only | 49.3% | 352 | – | 5.3% | 73 / 60 / 43 / 21 |
| MathVision | Instruct | 23.7% | 519 | – | 9.0% | 28 / 28 / 28 / 11 |
| | SFT | 20.3% | 389 | 232 | 0.7% | 25 / 12 / 21 / 23 |
| | SFT + GRPO | 22.7% | 329 | 175 | 1.0% | 26 / 21 / 27 / 17 |
| | RL-only | 26.7% | 529 | – | 8.7% | 33 / 27 / 28 / 19 |

Reasoning tokens are estimated as answer tokens × the REASONING block's share of characters (tagged models only).

**What changed with GRPO.**

- **The shortening is in the reasoning.** Estimated reasoning tokens fell by about a quarter on every benchmark: GeoQA+ 186 → 139, MathVista 120 → 101, MMMU 186 → 140, MathVision 232 → 175. The total length fell less.
- **Most of the drop happened early.** It had already happened by step 50 (148 reasoning tokens on GeoQA+), while accuracy kept rising afterwards (73.0 → 74.5 → 76.8% at steps 50, 100, 120). So shortening alone does not explain the gain.

**Longer answers are less often right, but mostly because harder problems get longer answers.**

- **Within difficulty groups the pattern is weaker and inconsistent.** On easy GeoQA+ items, the longer half of answers is less often right for most models (SFT 92 vs 80%, Instruct 99 vs 88%). On medium and hard items the direction varies, and groups are small.
- **The within-item test finds nothing among same-style models.** On items where exactly one model of a pair is right, the right answer is the relatively shorter one no more often than chance: SFT vs GRPO and Instruct vs RL-only give no p < 0.05 on any benchmark (lowest: SFT vs GRPO on MathVision, p = 0.086).
- **Mixed pairs are inconsistent.** Pairs of a tagged and an untagged model give significant results in opposite directions on different benchmarks: on MathVista the right answer is relatively *longer* (Instruct vs GRPO 74 vs 129, p < 0.001), on MMMU relatively *shorter* (RL-only vs GRPO 49 vs 23, p = 0.003). This is because untagged models' lengths vary far more with question type (MathVista median 127, p90 423 tokens), so their relative length still partly reflects the question type rather than the answer. These pairs are not evidence either way.
- **Truncation is a real cost for the untagged models.** Instruct and RL-only hit the 1,024-token limit on up to 9% of MathVision and 5% of MMMU items, and a truncated answer is scored wrong. The tagged models stay at or below 1%.

## 4. Interpretation

1. **No evidence of overthinking in the usual sense.** Neither model keeps reasoning after it has reached the answer in a way that changes the answer for the worse more often than for the better. The last quarter of the reasoning, where the computation is finished, is where both models gain most. Methods that cap or penalise length, popular for long reasoning traces in text models, have no target here: these traces are short (150–210 tokens), and cutting any of them costs accuracy.
2. **What GRPO changed is the quality of the final step, not how much is written.** GRPO answers are 25% shorter, but the probe shows the gain comes from fewer derailed conclusions: 16 vs 39 abandoned correct answers, with unchanged late fixes. RL with an accuracy reward improved how often the decisive step is right; the shortening was a side effect that cost nothing.
3. **GRPO's reasoning is more often confirmatory.** GRPO already has its final answer before any reasoning on 72% of items. For those items the written reasoning does not change the answer. This is consistent with a faithfulness concern (reasoning that justifies an answer already chosen), though the probe cannot tell whether the model "knew" the answer or guessed it the same way twice. Where GRPO's reasoning does change the answer, it is right about four times as often as wrong (69 vs 16).
4. **The remaining failure pattern is a target for later work.** Abandoned answers typically follow a wrong fact asserted mid-reasoning or a computed value that matches no option, followed by an arbitrary pick. An option-consistency check (penalise "closest option" picks) or filtering such traces out of RL data is a cheaper and more targeted intervention than a length penalty. This is relevant for E4.7.

## 5. Limitations

- **One seed per model; GeoQA+ only for the probe.** The probe was not repeated on MathVista or MMMU, where answers are shorter and less computational.
- **The probe measures what the model would answer when forced, not what it "knows".** At small fractions, a forced answer can be a guess (25% chance on four options). The guess is the same letter each time, so abandoned-correct counts include cases where a lucky first guess was overturned. The comparison with late fixes, which have the symmetric definition, controls for this, but the absolute counts should be read with that in mind.
- **Cuts are by tokens, not by reasoning steps.** The last quarter contains the final computation for most items, so "used to the end" partly reflects where the computation sits in the text. The test shows the end is needed; it does not show the beginning could be dropped.
- **Untagged models are not probed.** Instruct and RL-only, whose long answers and truncation would be the more natural overthinking candidates, appear only in the descriptive audit.
- **The length audit is descriptive.** Difficulty groups come from three other models, and relative lengths still differ in shape between tagged and untagged models (§3.1).

## 6. Consequences for the next experiments

- **No length penalty or truncation reward is needed** for these models: their reasoning is short and used. If length control is ever added, measure it with this probe.
- **E4.7 (quality-aware RL data selection):** traces whose reasoning ends in a value matching no option ("closest option" picks) are a concrete low-quality signal to filter on.
- **E4.6 (transfer):** the untagged models' truncation on MathVision and MMMU should be reported alongside accuracy, since it is a cost that RL with tags removes.

## 7. Reproduce

```bash
OUT=/content/drive/MyDrive/MMRM/research_stage_04/outputs
python -m pytest -q tests/test_overthinking.py tests/test_e4_5_verdict.py
python E4_5_overthinking.py audit --set output_root=$OUT                          # Part A, CPU
python E4_5_overthinking.py probe --tag sft --limit 20 --set output_root=$OUT     # smoke test
python E4_5_overthinking.py probe --tag sft --set output_root=$OUT                # about 30 min (L4)
python E4_5_overthinking.py probe --tag grpo_s42 --set output_root=$OUT           # about 30 min (L4)
python E4_5_report.py --set output_root=$OUT                                      # verdict, figure, examples
```

Outputs:

- `$OUT/e4_5/audit/` (`audit.md`, `audit.json`);
- `$OUT/e4_5/probe/<tag>/` (per-probe JSONL, `probe_summary.md`);
- `$OUT/e4_5/report/` (`verdict.md`, `summary.json`, `examples.md`, `fig_probe_curve.png`).

Code:

- `common/overthinking.py`: cutting, probe prompts, audit helpers.
- `E4_5_overthinking.py`.
- `E4_5_report.py`.
- `assistant_prefix` in `common/batched_generate.py`.

Plan and decision rule: `docs/E4_5_PLAN.md`.
