# E4.4 — Grounding-consistency reward: plan

As of 2026-12-02 · repo: `research_stage_04` · GPU: Colab L4 (22.5 GB) · one seed (42)

## Motivation

The models in this stage describe the diagram before reasoning (the `<CAPTION>` block), but nothing checks that description. E4.2 showed a sampled caption describing the wrong figure ("a circle with centre O and diameter AB" for a ruler-and-triangle problem), and the accuracy reward cannot tell a correct answer reached from a faithful description apart from one reached despite a hallucinated one. **E4.4 adds a reward for grounding-consistency: the geometric facts a model states in its caption must be supported by the question or by a reference description of the diagram.**

**Question.** Does adding a grounding-consistency reward to GRPO (1) reduce hallucinated diagram descriptions and (2) change GeoQA+ accuracy, compared with the same GRPO run without it (E4.2, `grpo_s42`)?

## What the reward checks

Rule-based, no extra model (`common/grounding.py`, new):

1. **Extract geometric entities** from a text: point labels (from segments, angles, polygons, "point A", "centre O"), segments `AB`, angles `∠ABC` / `∠A` / `∠1`, polygons (`△ABC`, `ABCD`), circles (`⊙O`, circle O), numeric values (`50°`, `13`, `2.5 cm`, `\frac{3}{2}`), and relation / shape words (parallel/∥, perpendicular/⊥, right angle, diameter, radius, chord, tangent, midpoint, bisector, inscribed, congruent, isosceles, parallelogram, rhombus, …). Normalised so `AB` = `BA`, `∠ABC` = `∠CBA`, `50°` = `50 degrees` = `50^\circ`; LaTeX is read.
2. **Supported set** = entities of the question text **with the answer options removed** (an option value in a caption is a guess, not a description) ∪ entities of the item's **reference caption** (the `<CAPTION>` of the GPT-4o reference trace, stored in both splits). It is closed under what these imply: the sides of a stated triangle or polygon, the arms of a stated angle, `∠C` ↔ `∠ACB`, right angle ↔ 90° ↔ perpendicular.
3. **Grounding reward** (per completion) = F₀.₅ of the completion's caption:
   - *precision* = share of the caption's entities that are in the (closed) supported set;
   - *recall* = share of the **reference caption's** entities the caption covers (the question's if an item has no reference caption), so a caption is not asked to state the question's unknown;
   - F₀.₅ weights precision over recall, so an empty or one-word caption cannot score well. No `<CAPTION>` block, or a caption with no entities → 0.

   *Built and tested (`common/grounding.py`, `tests/test_grounding.py`, 2026-12-02).* On 126 real GeoQA+ reference captions the extractor reads every caption, and a reference caption scores 1.0 against itself. Against the question alone, reference captions have mean precision 0.85: 58% of them state something the question does not (point labels, extra segments, "inscribed", …), which is why the reference caption is part of the supported set. A one-line caption ("A triangle ABC.") keeps F₀.₅ ≈ 0.78 (precision 1.0, recall 0.41) against 1.0 for a full faithful one: with weight 0.2 the incentive to describe the figure fully is small (≈ 0.04 reward), by design; the reward mainly penalises unsupported statements.

Total reward = 1.0 × accuracy + 0.1 × format + **0.2 × grounding**. The weight keeps accuracy dominant (a perfect caption is worth one fifth of a correct answer); no weight sweep is planned for the pilot.

## Reuse of earlier work

| Component | Reused? | Notes |
| --- | --- | --- |
| Splits (2,464 RL / 400 test, diagram-disjoint), labels, label audit | **Yes, unchanged** | Both splits already contain the reference trace |
| Starting policy | **Yes: E4.1 SFT adapter (cold start)** | E4.3 found only SFT → GRPO beat Instruct significantly, and the grounding reward needs a `<CAPTION>` block, which only the SFT-initialised model writes |
| GRPO settings, prompts and order, seed, steps, loss | **Yes, identical to E4.2 `grpo_s42`** | So E4.4 vs E4.2 is a paired comparison that differs only in the extra reward term |
| `E4_2_grpo.py` | **Yes, extended** | New `--reward-set grounding` option adds the third reward function and passes the reference caption to it as a dataset column |
| Accuracy and format rewards, strict scorer | **Yes, unchanged** | Primary endpoint scored exactly as in E4.2 |
| Evaluation harness `E4_2_eval.py`, batched generation, batch sizes | **Yes, unchanged** | New run is evaluated on the same items and batches as `grpo_s42` |
| Statistics (`common/stats.py`), paired bootstrap over diagrams, McNemar | **Yes** | |
| E4.2 run `grpo_s42` and its evaluations | **Yes, as the comparison arm** | No re-run needed |
| Report | **New `E4_4_report.py`**, built on `E4_2_report.py` helpers | Needs the new grounding metric on test outputs |

**Where reuse does not fit, and why:**

- **A true image-grounding check is not feasible here.** Checking captions against the image itself would need diagram annotations (GeoQA+ has none in our data) or a second vision model as a judge in the RL loop. The L4 is already at 19.5 of 22.5 GB during GRPO, so a judge model does not fit; an external API judge would be slow, costly and would send research data outside. The reference caption is therefore used as **pseudo-ground truth**. It was written by GPT-4o and may itself contain errors; the label audit validated answers, not captions (Task 1 adds a small caption check).
- **The grounding metric is new**, so it cannot be validated by reusing earlier checks. Task 1 validates it on outputs we already have before any GPU time is spent (go/no-go below).
- **The Instruct and RL-only models are not comparison arms**: they write no `<CAPTION>` block, so the grounding metric is undefined for them.

## Pre-registered decision rule (fixed before the E4.4 run)

Paired comparison E4.4 (accuracy + format + grounding) vs E4.2 `grpo_s42` (accuracy + format) on the GeoQA+ test (400 items, 225 diagrams); 95% CIs by bootstrap over diagrams.

**Co-primary endpoints**

- **G (grounding):** mean caption **precision** on the test set (share of caption entities supported by question ∪ reference caption). Δ_G = E4.4 − E4.2.
- **A (accuracy):** GeoQA+ test accuracy, strict scorer (as in E4.2). Δ_A = E4.4 − E4.2, exact McNemar test.

| Verdict | Condition |
| --- | --- |
| Grounding reward helps both | Δ_G CI lower > 0 **and** Δ_A ≥ +3 pts, CI lower > 0, p < 0.05 |
| Better grounding at no detectable accuracy cost | Δ_G CI lower > 0 and Δ_A CI contains 0 or above |
| Grounding-accuracy trade-off | Δ_G CI lower > 0 and Δ_A CI upper < 0 |
| No grounding effect | Δ_G CI contains 0 (accuracy reported descriptively) |
| Grounding got worse | Δ_G CI upper < 0 |

**Secondary (CIs, not tested):** caption recall and F₀.₅; share of captions with at least one unsupported entity; accuracy split by whether the caption was faithful; MathVista and MMMU guardrails in E4.2 wording; answer length; training curves of both runs; learning curve at steps 0, 50, 100, 120.

**Power.** Δ_A has the E4.2 detectable effect (≈ 7 pts). Caption precision is a continuous per-item score, so Δ_G should be measurable with much smaller effects; Task 1 estimates its spread.

## Tasks

1. **Grounding metric and go/no-go** (CPU only, no GPU).
   - `common/grounding.py` (entity extraction, precision / recall / F₀.₅, TRL reward function) with unit tests on geometry phrasings — *done*.
   - `E4_4_grounding_check.py score`: applies it to the **existing** test outputs (`e4_2/eval/sft`, `grpo_s42`, `grpo_s42_ckpt50/100`) and to the reference captions; per-tag precision, recall, share of captions with an unsupported entity, accuracy split by faithful vs not, Δ precision `grpo_s42` − `sft` with its SE (power for Δ_G).
   - `E4_4_grounding_check.py make-page`: hand check of **20** `grpo_s42` test items (15 with at least one flagged entity, 5 without; seed 0). For each flagged entity: real error / false flag / can't tell; per item: reference caption right / minor error / wrong, and whether the caption has errors the metric missed. `summarize` reports the rates with Wilson CIs and the decision.
   - **Go only if all three hold** (fixed now, before the hand check):
     - (a) room to improve: `grpo_s42` mean caption precision < 0.90, or ≥ 15% of its captions have an unsupported entity;
     - (b) the metric tracks real errors: > 50% of the judged flagged entities are real errors;
     - (c) the reference is usable: ≤ 20% of judged reference captions are "wrong" ("minor error" counts as usable).

     Otherwise stop and report why: a reward built on a broken metric would be worse than none. Caveat: flagged entities from one false statement are correlated (a hallucinated "chord PQ" gives point P, point Q and segment PQ), so the (b) CI is optimistic; the per-kind breakdown is reported too.
   - *Result (2026-12-03): **NO-GO** (criterion b failed).* `score`: caption precision SFT 0.957, `grpo_s42` 0.962, Δ +0.005 [−0.002, +0.013] (225 diagrams). 28.0% of `grpo_s42` captions have at least one unsupported entity, so (a) passes on that share (precision alone would not). Captions with a flagged entity were answered correctly less often (72.3% vs 78.5%); this is descriptive only and confounded by item difficulty. Hand check (20 `grpo_s42` items, 18 flagged entities): only **5/18 = 27.8% are real errors** (95% CI 12.5–50.9%), against the > 50% required. Most false flags are true statements that neither the question nor the reference caption makes: relation/shape 0 real / 5 false, value 0/2, polygon 1/3, circle 0/1; segment 2/1, angle 1/1, point 1/0. Reference captions: right 12, minor error 5, wrong 3 (15%), so (c) passes. In 2/20 captions the metric missed real errors. As pre-registered, no training run. The reward would mostly penalise true but unstated facts, teaching the model to restate the question, while the real hallucinations it could remove are few (about 28% × 28% ≈ 8% of captions).
   - Commands (Colab, CPU runtime is enough):

     ```bash
     python E4_4_grounding_check.py score --set output_root=$OUT
     python E4_4_grounding_check.py make-page --set output_root=$OUT   # → $OUT/e4_4/grounding_check/grounding_check.html
     python E4_4_grounding_check.py summarize grounding_check_results.json --set output_root=$OUT
     ```

2. **Training option** in `E4_2_grpo.py` (`--reward-set grounding`) and launcher `E4_4_reward_surgery.py`; CPU test with the tiny model; smoke test on the L4 (step-0 policy reproduces the SFT evaluation; grounding reward non-zero and varying; peak GPU < 21 GB).
3. **Full run** (120 steps, ≈ 3.3 h, same as E4.2) and evaluation: GeoQA+ final + checkpoints 50 and 100 (≈ 1.5 h), then MathVista / MMMU / MathVision (≈ 3.5 h).
4. **Report** (`E4_4_report.py`, verdict per the rule above) and write-up `docs/E4_4_GROUNDING.md`; README row and progress log.

## Risks

| Risk | Sign | Response |
| --- | --- | --- |
| Metric does not track real errors | Task 1 hand check | Stop before training; report |
| Reward hacking: caption copies the question | Precision ≈ 1, recall flat, captions near-identical to question | Recall term (F₀.₅) penalises missing diagram facts; report copying share |
| Grounding reward crowds out accuracy | Accuracy reward falls during training | That is the "trade-off" verdict; report it |
| Reference captions wrong | Task 1 hand check | Report the error rate; treat Δ_G as relative to GPT-4o descriptions |
| Time | — | Primary needs only training + GeoQA+ eval (≈ 5 h); transfer benchmarks can follow |
