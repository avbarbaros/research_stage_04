# Stage 4 — RL post-training of a vision-language model: one-page summary

Qwen2.5-VL-7B-Instruct · LoRA · single NVIDIA L4 (Colab) · E4.1–E4.6 completed, E4.7 deferred · as of 2026-12-05

## Setup and data

| Item | Facts |
| --- | --- |
| Model | Qwen2.5-VL-7B-Instruct (8.3B), bf16; LoRA r 16 / α 32 on all attention + MLP projections, 47.6M trainable (0.57%) |
| SFT (E4.1) | LLaVA-CoT-100k (98,582 GPT-4o traces in SUMMARY → CAPTION → REASONING → CONCLUSION format); 50,000 sampled, 1 epoch, 3,125 steps, 21.5 GPU-h |
| RL (E4.2, E4.3) | GRPO (TRL, Dr. GRPO loss, no KL); 8 completions × 4 prompts per step, 120 steps (480 prompts); about 3.3 h per run; rewards: accuracy 1.0 + format 0.1 |
| RL data | GeoQA+ held out from SFT: 11,364 rows on 5,998 diagrams → **2,464 RL prompts (1,366 diagrams) / 400 test items (225 diagrams)**, diagram-disjoint from SFT and from each other; label audit 0 / 49 wrong |
| Evaluation | One batched greedy harness (≤ 1,024 tokens) for every model: GeoQA+ test (400), MathVista testmini (1,000), MMMU val (300), MathVision (300); E4.6 adds Geometry3K (598), ChartQA, AI2D, POPE (300 each) |
| Statistics | Paired over items (GeoQA+: bootstrap over diagrams), exact McNemar, decision rule fixed before every run. One seed per model; detectable effect ≈ 7 pts on GeoQA+ |

## Results at a glance

| Exp. | Question | Pre-registered verdict | Key numbers |
| --- | --- | --- | --- |
| **E4.1** | Does LLaVA-CoT SFT improve accuracy? | **No change** | MathVista 0.0 [−2.9, +2.9], MathVision −1.0, MMMU −1.2 pts; four-tag format learned, answers about 60% longer |
| **E4.2** | Does GRPO on SFT improve held-out geometry? | **RL helps (pilot)** | GeoQA+ 71.5 → **76.8%**, **+5.2 [+0.3, +10.3]**, p = 0.046; vs Instruct +7.2, p = 0.002; no guardrail cost |
| **E4.3** | Is the SFT cold start needed? | **No measurable benefit** (near miss) | Cold start − RL-only **+4.8 [−0.3, +10.0]**, p = 0.070; RL-only − Instruct +2.5 (n.s.) |
| **E4.4** | Grounding-consistency reward? | **NO-GO (stopped before training)** | Only 5 / 18 flagged caption entities were real errors (27.8% < 50% required) |
| **E4.5** | Do the models overthink? | **No: reasoning used to the end** | Accuracy gain from the last 25% of the reasoning: SFT +7.8, GRPO +13.8 pts; GRPO abandons fewer correct answers (**−5.8 [−9.2, −2.4]**) |
| **E4.6** | How far does GeoQA+ RL transfer? | **Negative transfer** (near rung) | Geometry3K **−4.0 [−7.5, −0.5]**, p = 0.034; ChartQA / AI2D / POPE no change (drops > 2 pts ruled out) |
| **E4.7** | Quality-aware RL prompt selection (MAVERIC) | **Deferred** | CPU-only curation design kept in `E4_7_PLAN.md` |

E4.1 numbers are from its own single-item evaluation. E4.2–E4.6 re-evaluated every model with the batched harness: MathVista Instruct 61.4%, SFT 61.2%.

## Figures

<p>
<img src="figures/e4_1/fig_training_loss.png" width="49%" alt="E4.1 SFT training loss">
<img src="figures/e4_2/fig_learning_curve.png" width="49%" alt="E4.2 GeoQA+ learning curve">
</p>
<p>
<img src="figures/e4_5/fig_probe_curve.png" width="49%" alt="E4.5 early-answer probe">
<img src="figures/e4_6/fig_ladder.png" width="49%" alt="E4.6 transfer ladder">
</p>

*Top left: SFT loss falls in the first 5% of training, then stays flat (format learned early). Top right: GRPO GeoQA+ test accuracy rises steadily over 120 steps. Bottom left: forced-answer accuracy is flat until the last quarter of the reasoning. Bottom right: GRPO's gain stays in-domain, and Geometry3K is the only significant change, a loss.*

## Insights

1. **SFT teaches format, not accuracy, but the format is what makes RL work.** SFT alone left accuracy unchanged. SFT → GRPO was the only route that beat Instruct significantly (+7.2). RL from Instruct learned little (+2.5, n.s.): it never adopted the tags, wrote longer answers, and lost more completions to truncation.
2. **The RL gain is real but narrow.** It holds on held-out GeoQA+ and on GeoQA-family items in MathVista (+11.3), but not on geometry from other sources, and it **costs 4 points on free-form Geometry3K**. SFT = Instruct there (240 / 598 each), so the loss comes from RL. Charts, science diagrams and hallucination are unaffected.
3. **RL improved the decisive final step, not the amount of reasoning.** GRPO answers are 25% shorter. Its reasoning is still needed to the end, and its gain matches the drop in abandoned correct answers (−5.8 vs +5.2 accuracy). A length penalty has nothing to target. GRPO's answer is already fixed before any reasoning on 72% of items (SFT 52%), which raises a faithfulness question.
4. **The remaining errors are unchecked answers.** Errors include "closest option" picks when the computed value matches no option, invented arithmetic (180 − 123 − 90 written as 6), and wrong theorems stated confidently. With multiple-choice rewards a lucky guess earns full reward, so the reward reinforces guessing. This points to the training prompts (E4.7) rather than to longer training.
5. **Checking a metric on CPU before training saved GPU time.** E4.4's grounding reward failed a 20-item hand check, and no training run was spent on it. E4.6's scorer smoke test caught a fraction-parsing bug before the full runs.

**Limitations.** All RL results rest on one seed. Several verdicts sit at the threshold (E4.2 p = 0.046, E4.3 p = 0.070, E4.6 p = 0.034), and effects below about 7 pts on GeoQA+ (5 pts on Geometry3K) cannot be resolved. **Next:** replicate E4.2 with seeds 43 and 44; add Geometry3K as a standing guardrail; run E4.7 with source-diverse, guess-resistant prompts curated on CPU.

Details: `docs/E4_1_SFT.md`, `E4_2_GRPO.md`, `E4_3_COLD_START.md`, `E4_4_GROUNDING.md`, `E4_5_OVERTHINKING.md`, `E4_6_TRANSFER.md`, `E4_7_PLAN.md`.
