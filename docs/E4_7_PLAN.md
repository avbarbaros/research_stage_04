# E4.7 — Quality-aware RL prompt selection (MAVERIC for RL): plan

As of 2026-12-04 · repo: `research_stage_04` · GPU: Colab L4 (22.5 GB) · training: GRPO as in E4.2, only the prompt set changes

> **Status (2026-12-05): deferred to future work. Nothing was implemented or run.** Stage 4 ran out of time before the thesis proposal. This file keeps the design for a later stage.
>
> **The design below is partly superseded.** It scores the pool with 8 SFT rollouts per prompt. That costs about 8 h of GPU (more than the 3.3 h training run it is meant to improve) and contradicts MAVERIC's premise of cheap curation that saves GPU time. The revised design that replaced it is in [Revised design (CPU-only curation)](#revised-design-cpu-only-curation-2026-12-04) at the end of this file. The motivation, arms structure, evaluation and decision-rule format above it still apply, except where the revised design says otherwise.

## Motivation

E4.2 trained GRPO on **480 prompts drawn at random** from a pool of 2,464 held-out GeoQA+ items: 120 steps × 4 prompts. Three later findings suggest that many of those prompts were wasted or harmful:

- **Wasted compute (E4.2).** On average 27% of prompt groups had the same reward for all 8 completions. Such a group gives GRPO no gradient. These are prompts the SFT model always or never solves.
- **Rewarded guessing (E4.5, E4.6).** GRPO's remaining errors, and its extra errors on Geometry3K, are answers that are never checked. They include "closest option" picks, where the computed value matches no option and a letter is chosen anyway. A rollout that guesses the right letter gets the same reward as one that solves the problem, so prompts that invite guessing reinforce guessing.
- **Narrow transfer (E4.6).** The RL gain did not carry to geometry from other sources (Geometry3K −4.0 points).

MAVERIC (Barbaros & Arıca; [github.com/avbarbaros/maveric](https://github.com/avbarbaros/maveric)) selects a small, high-quality training set from a large candidate pool:

1. score every candidate on a 2-D quality vector;
2. define an "ideal point" at high percentiles of both axes;
3. rank candidates by Mahalanobis distance to that point (using the covariance of the candidates);
4. keep a fixed, class-balanced budget.

In MAVERIC the axes measure image–text quality for supervised CLIP fine-tuning. **E4.7 keeps the selection machinery and replaces the axes with two that measure how useful a prompt is for RL.**

**Question.** At a fixed budget of 480 prompts and an otherwise identical GRPO run, does MAVERIC-style selection on [learnability, reasoning consistency] beat random selection on held-out GeoQA+? Does it change the guardrails and the Geometry3K transfer cost?

## Design decisions (made 2026-12-04)

| Decision | Choice | Why |
| --- | --- | --- |
| Prompt pool | **GeoQA+ only**: the same 2,464-item E4.2 RL split | Only the selection rule changes. The existing E4.2 run (`grpo_s42`) is the random-selection arm at no GPU cost. Mixed-source pools are left for later |
| Quality axes | **Policy-aware**: learnability and reasoning consistency, both measured on the SFT policy | They measure usefulness for RL, not relevance to a target set |

## Method

### 1. Pool scoring (GPU, once)

For every pool item, sample **k = 8 completions from the SFT model** under the GRPO rollout settings:

- temperature 1.0, top-p 1.0, at most 768 new tokens, same prompt and image cap.

This is exactly the group GRPO would see for the item at step 0. Each completion gets:

- **reward:** the E4.2 accuracy reward (strict scorer);
- **consistency flag:** whether the chosen option is supported by the completion's own reasoning (rule below).

Per item:

| Score | Definition | Range | Meaning |
| --- | --- | --- | --- |
| Pass rate p̂ | correct completions / k | 0–1 | difficulty for the starting policy |
| **q_learn** | p̂ (1 − p̂) | 0–0.25 | learnability: the variance of a 0/1 reward. It is 0 when every completion gets the same reward, i.e. no GRPO gradient, and highest at p̂ = 0.5 |
| **q_cons** | share of the k completions whose chosen option is supported by their reasoning | 0–1 | how much the reward on this item reflects reasoning rather than guessing |

**Consistency rule.** A completion is *consistent* if either:

- the last numeric value computed in its `<REASONING>` block equals the value of the option named in its `<CONCLUSION>` (within 1% relative, after the unit and LaTeX normalisation of `common/rewards.py`); or
- the option has no numeric value (text or expression options) and its text appears in the reasoning.

It is *inconsistent* when it names an option whose value the reasoning never reached: a "closest option" pick or a guess. Completions with no readable option count as inconsistent. The rule is unit-tested and hand-checked before use (Task 3).

**Cost.** 2,464 × 8 = 19,712 sampled completions. The batched generator gains a sampling mode that generates the 8 completions of one prompt together (`num_return_sequences = 8`). The smoke test measures throughput. Pre-registered fallback if the full pool would take more than 5 h: a seed-42 random sub-pool of 1,200 items, still k = 8. The sub-pool is a random sample of the same pool, so the random arm stays a valid comparison.

### 2. MAVERIC selection

This is MAVERIC's curation step (README §3, "Mahalanobis curation"), with the RL quality vector **q = [q_learn, q_cons]**:

1. **Classes.** GeoQA+ has no class labels, so each item is assigned a problem type by a keyword rule on the question: **angle** (angle, °, ∠, degree), **length** (length, distance, radius, diameter, side, height, chord), **other** (area, perimeter, ratio, trigonometry and the rest). This is unit-tested.
2. **Budget per class** is proportional to the class's share of the pool (largest remainder), 480 in total. Unlike MAVERIC's equal per-class budget, this keeps the problem-type mix the same as in a random draw, so the comparison isolates quality from composition.
3. **Within each class:**
   - ideal point μ* = [P₉₉.₉₉(q_learn), P₉₉.₉₉(q_cons)], the MAVERIC fine-grained setting;
   - covariance Σ of the class's quality vectors, regularised as Σ + 10⁻⁶ I;
   - candidates ranked by ascending Mahalanobis distance to μ*; the closest n_c are kept.
4. **Diagnostics of the selected set against the random draw:**
   - mean p̂;
   - share of zero-variance items;
   - mean q_cons;
   - diagrams covered;
   - problem-type mix.

The implementation follows the MAVERIC reference code (`maveric/quality/filters.py`) and is unit-tested on synthetic data with a known answer.

### 3. Arms

All arms use the E4.2 configuration unchanged (`config.yaml` `grpo:`):

- Dr. GRPO, β = 0, 8 generations;
- 4 prompts × 8 = 32 completions per step, 120 steps, seed 42;
- start from the E4.1 SFT adapter.

The arms differ only in `grpo.train_file`.

| Arm | Prompts (480) | Status | Priority |
| --- | --- | --- | --- |
| **Random** | first 480 prompts of E4.2's seeded order from the full pool | **exists**: `grpo_s42` (E4.2) | — |
| **MAVERIC-RL** | Mahalanobis selection on [q_learn, q_cons] | new run: `e4_7_mav_s42` | **1** |
| Learnability filter | random 480 among items with 0 < p̂ < 1 (the "drop zero-variance prompts" filter used in DAPO-style dynamic sampling) | new run: `e4_7_lfilt_s42` | 2 |

**Why the learnability-filter arm matters.** Without it, a gain for MAVERIC-RL could come simply from dropping zero-variance prompts, a known trick. The filter arm tells us whether the 2-D Mahalanobis selection and the consistency axis add anything beyond it.

**Reconstructing the random arm's prompts.** TRL's sampler is seeded. The 480 prompts E4.2 actually trained on are rebuilt on CPU by instantiating the same sampler, then checked against the prompt ids logged at steps 25–100 (`samples/step_<k>.jsonl`). This gives their p̂ and q_cons for the diagnostics, without a GPU.

### 4. Evaluation

Same harness as E4.2 and E4.6 (`E4_2_eval.py`): greedy decoding, same items and batch composition.

| Benchmark | n | Role |
| --- | ---: | --- |
| GeoQA+ held-out test | 400 | **Primary endpoint** |
| MathVista testmini | 1,000 | Guardrail |
| MMMU validation | 300 | Guardrail |
| Geometry3K test | 598 | Transfer guardrail (E4.6): does selection change the cost? |
| MathVision test | 300 | Secondary |

The checkpoint at step 50 is also evaluated on GeoQA+, as in E4.2, to compare learning speed.

**Statistics.** As in E4.2:

- paired over items; GeoQA+ CIs from a bootstrap over diagrams;
- exact McNemar test on the primary endpoint;
- readability split.

## Pre-registered decision rules (fixed before any E4.7 training)

**Gate before training (Task 3).** Both checks are made on the scored pool, before any GRPO run:

| Check | Pass condition | If it fails |
| --- | --- | --- |
| Consistency rule is valid | Hand check of 30 completions flagged *inconsistent* (sampled across p̂ levels): ≥ 70% are true cases, i.e. the chosen option is not what the reasoning computed | Drop q_cons; run a 1-D selection on q_learn and report E4.7 as "learnability selection". The MAVERIC-RL arm then coincides with the filter arm, and only one run is made |
| q_cons carries information | Among items with 0 < p̂ < 1, q_cons has an interquartile range ≥ 0.15 | Same as above: a nearly constant axis makes the 2-D selection equal to the 1-D one |

**Primary: MAVERIC-RL − Random on GeoQA+ test**, E4.2 thresholds:

| Verdict | Condition |
| --- | --- |
| Selection helps (pilot) | Δ ≥ +3 pts, CI lower > 0, McNemar p < 0.05 |
| Positive but below threshold | CI lower > 0, but Δ < +3 or p ≥ 0.05 |
| No measurable effect | CI contains 0 |
| Selection hurts | CI upper < 0 |
| Helps in-domain, costs transfer | Primary passes, and MathVista or MMMU has CI upper < 0 |

**Secondary (CIs, not tested):**

- MAVERIC-RL − Learnability filter on GeoQA+ (does the second axis add anything?);
- Geometry3K, MAVERIC-RL − Random (does selection reduce the transfer cost?);
- MathVision;
- step-50 GeoQA+ accuracy;
- training diagnostics.

**Manipulation check (descriptive).** The selection did what it was meant to do if, during training:

- the share of zero-variance groups falls well below E4.2's 27%;
- the training reward starts nearer 0.5.

If not, any outcome is uninterpretable and is reported as such.

**Power.** With 400 test items on 225 diagrams, the detectable effect is about 7 points (E4.2). The whole RL effect in E4.2 was +5.2. A data-selection effect at a fixed budget is likely smaller, so **"No measurable effect" is the most likely primary outcome even if selection helps**. The manipulation check and the learning speed at step 50 carry the mechanistic evidence. One seed per arm, as in E4.2–E4.6.

## Reuse of earlier work

| Component | Reused? | Notes |
| --- | --- | --- |
| E4.2 RL pool, test split, rewards, GRPO script and config | **Yes, unchanged** | Only `grpo.train_file` and the run name differ |
| E4.2 random run (`grpo_s42`) and its evaluations, incl. E4.6 Geometry3K | **Yes**: the random arm | No new GPU time |
| Batched generation (`common/batched_generate.py`) | **Yes, extended** | Sampling mode: `do_sample`, temperature, `num_return_sequences`; greedy path unchanged |
| Evaluation harness, statistics, report helpers (`E4_2_eval.py`, `common/stats.py`, `E4_2_report.py`) | **Yes** | New `E4_7_report.py` on the same helpers |
| MAVERIC Mahalanobis curation | **Ported** | About 40 lines of numpy in `common/rl_selection.py`, checked against the reference code's behaviour |

**Where reuse does not fit, and why:**

- **The MAVERIC package is not imported.** It is built around CLIP, REACT and ELEVATER, and its selection runs in a GUI tab. Only the ranking step is needed, so porting it is simpler and testable.
- **There is no existing "closest option" detector.** E4.5 described the pattern from examples but never counted it automatically. The consistency rule is new and gets its own validity check (lesson from E4.4: check a new metric by hand before training on it).

## Tasks

1. **Code (CPU):**
   - sampling mode in `common/batched_generate.py`;
   - `common/rl_selection.py`: consistency rule, problem-type classes, q vector, Mahalanobis selection, learnability filter;
   - `E4_7_quality_rl.py` with subcommands `score` (GPU), `select`, `random-arm` (sampler reconstruction) and `gate`, plus `E4_7_report.py`;
   - unit tests;
   - CPU end-to-end with the tiny model.
2. **Smoke test (L4):** score 32 pool items with k = 8. Accept if:
   - pass rates are plausible (mean p̂ near SFT's 71.5% greedy accuracy, which should sit a little lower under sampling);
   - throughput gives the full-pool time (otherwise use the fallback);
   - memory fits.
3. **Pool scoring and gate:**
   - full scoring run;
   - `gate` writes the hand-check page (30 flagged completions) and the q_cons spread;
   - you judge the page;
   - go / 1-D fallback per the gate table.
4. **Selection (CPU):**
   - MAVERIC-RL and learnability-filter sets;
   - random-arm reconstruction and its check against the logged ids;
   - diagnostics table.
5. **Training:** MAVERIC-RL first (about 3.3 h), then the learnability filter (about 3.3 h).
6. **Evaluation:** each new model on the five benchmarks (about 3 h each) and step 50 on GeoQA+.
7. **Report:** `E4_7_report.py` (verdicts, manipulation check, figure), write-up `docs/E4_7_QUALITY_RL.md`, README row and progress log.

**GPU budget:**

| Step | Time on the L4 |
| --- | --- |
| Scoring | ≤ 5 h |
| Two training runs | about 6.6 h |
| Evaluations | about 6.5 h |
| **Total** | **about 18 h**, all resumable |

If time runs short, the learnability-filter arm (priority 2) is dropped. The primary contrast needs only scoring, one training run and one evaluation (about 11 h).

## Risks

| Risk | Sign | Response |
| --- | --- | --- |
| Scoring too slow | smoke-test throughput | 1,200-item sub-pool (pre-registered) |
| Consistency rule misfires (E4.4 pattern) | gate hand check < 70% | 1-D learnability selection; say so |
| Offline scores go stale: p̂ is measured on the SFT policy, and the policy changes during training | — | 120 steps is short (E4.2 training reward moved 0.72 → 0.77); report as a limitation. Online re-scoring is out of scope |
| Selected set is easier or harder overall than random | diagnostics: mean p̂ | Reported; the class-proportional budget keeps the problem-type mix fixed |
| Effect too small to detect | — | Expected (see Power); report the manipulation check and learning speed |

## Revised design (CPU-only curation, 2026-12-04)

This section replaces Method §1–2, the GPU part of the budget and the primary endpoint above. It was discussed but not pre-registered, because no run was made.

### Why it changed

MAVERIC's benefit is curation on CPU, followed by training on less data with less GPU time, for equal or better accuracy. Scoring with rollouts would cost more GPU time than the training it saves. The revised design therefore:

- **scores every pool item on CPU only,** from text it already carries (question, options, label `gt`, GPT-4o reference answer). Images are not embedded, and CLIP was left out because it handles geometry diagrams poorly;
- **changes the endpoint to efficiency:** a curated set *smaller* than E4.2's random 480 prompts, which should be non-inferior to random-480 on GeoQA+ test (e.g. 240 prompts, 60 steps, about 1.6 h of training, lower CI bound > −3 points). A random-set run of the same size tests superiority at equal budget. The curated size was not fixed; it was to be set after the CPU checks below, from the distribution of q_avg.

### Four quality signals (each a within-class percentile rank in [0, 1])

| Signal | Measures | Computation | Why it matters for RL |
| --- | --- | --- | --- |
| **s1 reliability** | Does the reference's *reasoning* reach the labelled option? | Label value = `choices[gt]`. Compare the final value assigned to the unknown in `<REASONING>` with it: 1 if within 1%, falling to 0 at the gap to the nearest other option. **s1 = 0** if `label_text` (the raw CONCLUSION) states a value after the letter that differs from `choices[gt]` ("B. 52°"). **Hard exclusion** if the reasoning value equals a *different* option | Comparing CONCLUSION with the label is circular: `gt` was derived from the CONCLUSION (`label_from_conclusion`). The gap between REASONING and CONCLUSION is the "closest option" pattern (E4.5), which teaches guessing |
| **s2 grounding** | Does the reference caption describe the diagram objects the question is about? | T = the question stem's drawn entities (segments, angles, polygons, circles, and points not implied by them; values and relation words excluded because captions copy them from the question). s2 = covered T / \|T\|, using E4.4's extractor and closure plus one new rule: an angle is covered if both its arms are in the caption. Empty T gives the class median | Items whose reference never described the key structure (e.g. the vertex of the given angle) reward perception luck |
| **s3 difficulty band** | Learnability proxy without rollouts | d = number of computation steps in the reference reasoning; s3 = 1 − 2·\|rank(d) − 0.5\| (peaks at the median) | GRPO learns only from prompts the policy sometimes solves (E4.2: 27% of groups gave no gradient) |
| **s4 guess resistance** | Can the answer be reached by rough estimation? | g = smallest relative gap between numeric option values; s4 = 1 − rank(g). Items with non-numeric options get the median | With far-apart options a rough estimate picks the right letter and is rewarded; with close options only exact computation scores |

### Selection (MAVERIC §3)

- q_avg = mean(s1…s4); q_cons = 1 − std(s1…s4).
- Classes by question keyword: angle, length, other. Budgets proportional to pool shares, so composition matches a random draw.
- Per class:
  - ideal point at MAVERIC's coarse-grained percentiles (≤ 10 classes: p_avg = 99.99, p_cons = 25);
  - covariance Σ + 10⁻⁶ I;
  - rank by Mahalanobis distance to the ideal point.
- At most one question per diagram in the curated set.

### CPU gates (pre-training)

| Check | Pass condition | If it fails |
| --- | --- | --- |
| s1 hand check | 20 items with s1 < 0.5: ≥ 70% real problems | drop s1 |
| s2 hand check | 20 items below the 25th percentile of s2: ≥ 70% real coverage gaps (not style or extraction) | fix parser bugs once, else drop s2 |
| s3 validity | on the 400 GeoQA+ test items (existing SFT greedy answers), d predicts SFT error with AUC ≥ 0.6 (validation only, nothing fitted) | replace with one greedy SFT pass over the pool (about 1 h GPU) |
| redundancy | no pair of signals with \|Spearman ρ\| > 0.8 | merge the pair |

### Budget

| Step | GPU time |
| --- | --- |
| Scoring | 0 |
| Two short training runs (curated and random, same size) | about 3.2 h |
| Evaluations (GeoQA+, Geometry3K, MathVista, MMMU) | about 5–6 h |
| **Total** | **about 9 h**, vs about 18 h for the rollout design |

### Open points for whoever picks this up

- the curated size;
- whether the unknown's angle belongs in s2's target set;
- the step-count parser for s3;
- the s1 rule for options that are expressions, not numbers.

A sample of the existing extractor output on a real item is worked through in the 2026-12-04 design discussion: on the worked item, s2 = 1.00 / 0.75 / 0.00 for a full, partial and generic caption.
