# E4.4 — Grounding-consistency reward: report (stopped at the go/no-go check)

Stage 4 (RL post-training), experiment E4.4 · Qwen2.5-VL-7B-Instruct · CPU analysis of existing outputs, no training run · as of 2026-12-03

## Summary

**Question.** The models in this stage describe the diagram in a `<CAPTION>` block before reasoning, but no reward checks that description. E4.4 planned a rule-based **grounding-consistency reward**: a caption should state only geometric facts supported by the question or by a reference description of the diagram. The plan was to add it to the E4.2 GRPO run and compare the two.

**Outcome: NO-GO. The pre-registered validity check failed, so no training run was made.** Before spending GPU time, the plan required the metric behind the reward to pass three checks on outputs we already had (`docs/E4_4_PLAN.md`, Task 1). It failed the most important one: **only 5 of 18 flagged statements (27.8%, 95% CI 12.5–50.9%) were real errors**, against the > 50% required.

| Go-criterion (fixed before the hand check) | Result | |
| --- | --- | --- |
| (a) Room to improve: `grpo_s42` caption precision < 0.90, or ≥ 15% of captions with an unsupported entity | precision 0.962; 28.0% of captions flagged | pass |
| (b) The metric tracks real errors: > 50% of flagged entities are real errors | 5 / 18 = 27.8% | **fail** |
| (c) The reference is usable: ≤ 20% of reference captions wrong | 3 / 20 = 15.0% | pass |

What we learned:

- **RL with the accuracy reward did not change caption grounding.** Caption precision was 0.957 for SFT and 0.962 after GRPO: Δ +0.005 [−0.002, +0.013], with the bootstrap over 225 diagrams. E4.2's +5.2-point accuracy gain did not come with more faithful descriptions.
- **Captions with flagged content were answered correctly less often:** 72.3% vs 78.5% after GRPO, and 68.3% vs 73.0% for SFT. This is descriptive only. Harder diagrams probably cause both, and most flags turned out to be false.
- **A rule-based check against a text reference cannot separate hallucinations from true but unstated facts.** Most false flags were correct statements that neither the question nor the GPT-4o reference caption makes: a triangle being isosceles, a value read off the figure, a segment drawn in it.
- **Little real hallucination is left to remove.** At most about 9% of `grpo_s42` captions contain an error the metric catches, and in 2 of 20 hand-checked items it missed one.
- Trained on this signal, the model would mainly learn to **leave out true statements and restate the question**. That would be worse than no grounding reward, so the run was not made.

## 1. Motivation and planned design

E4.2 showed a sampled caption describing the wrong figure: "a circle with centre O and diameter AB" for a ruler-and-triangle problem. The accuracy reward cannot distinguish a correct answer reached from a faithful description from one reached despite a hallucinated one.

The planned E4.4 run would have been identical to the E4.2 run `grpo_s42` in everything except one extra reward term:

- **Start:** the E4.1 SFT adapter. Only that model writes a `<CAPTION>` block.
- **Settings:** the same RL prompts and order, 120 steps, Dr. GRPO, seed 42.
- **Reward:** 1.0 × accuracy + 0.1 × format + **0.2 × grounding**.
- **Endpoints:** caption precision and GeoQA+ accuracy, compared paired with E4.2.

A true check against the image was not feasible:

- GeoQA+ has no diagram annotations in our data.
- A second vision model as judge does not fit next to the policy on the L4 (GRPO already peaks at 19.5 of 22.5 GB).
- An external API judge would be slow and costly, and would send research data outside.

The reference caption written by GPT-4o in LLaVA-CoT was therefore used as a stand-in for the truth.

## 2. The metric (`common/grounding.py`)

Each caption is reduced to a set of geometric **entities**:

- point labels;
- segments (`AB` = `BA`);
- angles (`∠ABC` = `∠CBA`, `∠A`, `∠1`);
- polygons and circles;
- numeric values (`50°` = `50 degrees` = `50^\circ`; units dropped);
- relation and shape words (parallel, perpendicular, diameter, tangent, isosceles, rhombus, …).

LaTeX is read.

The **supported set** is the entities of the question, with the answer options removed, plus those of the reference caption. It is extended with what they imply:

- the sides of a stated triangle or polygon;
- the arms of a stated angle;
- `∠C` ↔ `∠ACB`;
- right angle ↔ 90° ↔ perpendicular.

Three scores per caption:

- **Precision:** the share of the caption's entities that are supported.
- **Recall:** the share of the reference caption's entities the caption covers.
- **F₀.₅:** the planned reward. It weights precision over recall; a missing or empty caption scores 0.

Checks before use:

- 20 unit tests (`tests/test_grounding.py`).
- On 126 real GeoQA+ reference captions, the extractor read every caption, and every reference scored 1.0 against itself.
- Reference captions add information. 61% of the 400 test items state something the question does not, and their precision against the question alone is 0.84. This is why the reference caption is part of the supported set.

## 3. Results

### 3.1 The metric on existing test outputs (`E4_4_grounding_check.py score`)

GeoQA+ held-out test, 400 items on 225 diagrams. Greedy outputs from the E4.2 evaluations; all four models wrote a `<CAPTION>` block on every item.

| Model | Precision mean | Recall mean | F₀.₅ | Captions with ≥ 1 unsupported entity | Unsupported per caption | Accuracy, no flag (n) | Accuracy, ≥ 1 flag (n) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 0.957 | 0.899 | 0.941 | 31.5% | 0.53 | 73.0% (274) | 68.3% (126) |
| GRPO, step 50 | 0.970 | 0.908 | 0.952 | 23.8% | 0.37 | 74.1% (305) | 69.5% (95) |
| GRPO, step 100 | 0.966 | 0.918 | 0.952 | 29.0% | 0.44 | 75.4% (284) | 72.4% (116) |
| GRPO, final (`grpo_s42`) | 0.962 | 0.913 | 0.948 | 28.0% | 0.43 | 78.5% (288) | 72.3% (112) |

- **Δ precision GRPO − SFT:** +0.005 [−0.002, +0.013], with the bootstrap over 225 diagrams. The detectable effect is about 0.011, so the comparison was not too weak to see a change; there was none.
- **The flagged share does not move with training.** It reads 31.5 → 23.8 → 29.0 → 28.0% across steps 0, 50, 100 and 120.
- **Median precision is 1.0 for every model.** Most captions restate the question and assert nothing unsupported.

Flagged entities by kind:

| Kind | SFT | `grpo_s42` |
| --- | ---: | ---: |
| relation / shape word | 46 | 40 |
| segment | 58 | 35 |
| polygon | 38 | 33 |
| angle | 18 | 31 |
| value | 17 | 21 |
| point | 27 | 10 |
| circle | 7 | 3 |

### 3.2 Hand check (`E4_4_grounding_check.py make-page` / `summarize`)

The hand check covered 20 `grpo_s42` test items, sampled with seed 0: 15 with at least one flagged entity and 5 without. For each item the reviewer compared the diagram with the model caption and the reference caption, marked every flagged entity as a real error or a false flag, judged the reference caption, and noted any errors the metric missed.

| Judgement | Result | 95% CI (Wilson) |
| --- | --- | --- |
| Flagged entities that are real errors | **5 / 18 = 27.8%** | 12.5–50.9% |
| Reference captions wrong | 3 / 20 = 15.0% (minor error 5, right 12) | 5.2–36.0% |
| Model captions with errors the metric missed | 2 / 20 = 10.0% | 2.8–30.1% |

| Entity kind | Real error | False flag |
| --- | ---: | ---: |
| relation / shape word | 0 | 5 |
| polygon | 1 | 3 |
| value | 0 | 2 |
| circle | 0 | 1 |
| segment | 2 | 1 |
| angle | 1 | 1 |
| point | 1 | 0 |

The kinds flagged most often in 3.1 (relation/shape words and polygons) were almost always false flags. Typical cases were correct facts visible in the diagram but written in neither text: "isosceles", a sub-triangle, a value marked in the figure. Flags on segments, angles and points were more often real, but they number only 6, too few to support a narrower reward (§4).

## 4. Interpretation

**Why the metric fails.** The reference caption is not a complete description of the diagram. It restates the question and adds a few facts. Anything else a model correctly reads off the figure is "unsupported" by construction. A precision reward therefore penalises extra correct perception as hard as hallucination, and the hand check shows the first is the more common case.

**What the reward would have taught.** About 28% of captions are flagged, but only about a quarter to a third of those flags are real. So at most about 9% of `grpo_s42` captions contain an error the metric could remove (28% × ≤ 5/15). The rest of the signal would push the model to drop true observations. The cheapest way to maximise this reward is to restate the question in the caption. That is the opposite of the intended effect, and would make the caption-precision endpoint improve while grounding got worse.

**Why the reward was not narrowed after the fact.** Keeping only the entity kinds that looked better (segments, angles, points: 4 real out of 6) would mean choosing the reward after seeing the data, on six entities. It would need a new pre-registered check on fresh items, and the room to improve would still be small.

**What this does not show.** It does not show that grounding rewards cannot work. It shows that a text reference written by another model is not a good enough stand-in for the diagram on GeoQA+. A workable version needs one of:

- structured diagram annotations, such as the point, line and relation lists in some geometry datasets;
- an image-based judge on larger hardware;
- a narrower reward that penalises only **contradictions**, such as a caption stating ∠A = 40° when the question says 50°. Such contradictions are likely rare, so this signal may be close to empty.

## 5. Limitations

- **The hand check is small:** 20 items and 18 flagged entities. The CI for criterion (b) reaches 50.9%, just above the threshold, so a real-error share just above 50% cannot be ruled out. Even at that upper bound, half the signal would be wrong.
- **One judge,** without a second rater.
- **Correlated flags.** Flagged entities from one statement are correlated (a hallucinated "chord PQ" yields point P, point Q and segment PQ), so the CI is somewhat optimistic.
- **Greedy outputs only.** The check used greedy test outputs. During GRPO the reward would score sampled completions at temperature 1.0, which hallucinate more, but the false-flag problem would be the same.
- **The accuracy split is descriptive only.** The split by flagged / not flagged is confounded by item difficulty and was not tested.

## 6. Consequences for the next experiments

- **E4.2 / E4.3 conclusions are unchanged.** No new run was made.
- **The metric stays as a diagnostic.** It is useful as a low-precision screen for caption changes, read alongside a hand check, but not as a training signal.
- **A grounding reward needs real diagram annotations.** If one is attempted later, it should use annotated diagrams rather than LLaVA-CoT reference captions; this is input for E5 (perception vs reasoning errors).
- **No GPU time was used.** The Task 1 check cost one CPU pass and a 20-item hand check, instead of about 5–8 GPU hours of training and evaluation.

## 7. Reproduce

```bash
OUT=/content/drive/MyDrive/MMRM/research_stage_04/outputs
python -m pytest -q tests/test_grounding.py
python E4_4_grounding_check.py score --set output_root=$OUT       # needs the E4.2 eval outputs
python E4_4_grounding_check.py make-page --set output_root=$OUT   # 20-item hand-check page
python E4_4_grounding_check.py summarize grounding_check_results.json --set output_root=$OUT
```

Outputs are written to `$OUT/e4_4/grounding_check/`:

- `summary.md` / `summary.json`;
- `<tag>_grounding.jsonl` (per-item scores and flagged entities);
- `grounding_check.html`;
- `hand_check.md` / `hand_check.json`.

Code:

- `common/grounding.py`: the metric and the TRL reward function, unused.
- `E4_4_grounding_check.py`: the Task 1 check.
- `tests/test_grounding.py`.

Plan and decision rule: `docs/E4_4_PLAN.md`.
