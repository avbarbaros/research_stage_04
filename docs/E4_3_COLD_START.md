# E4.3 — Cold start vs RL-only: pilot report

Stage 4 (RL post-training), experiment E4.3 · Qwen2.5-VL-7B-Instruct · single NVIDIA L4 (Colab) · one seed (42) per arm · as of 2026-12-01

## Summary

**Question.** Is the SFT cold start needed? E4.2 ran GRPO on top of the E4.1 SFT checkpoint ("cold start"). E4.3 runs the same GRPO directly from the Instruct model ("RL-only") and compares the two.

**Pre-registered verdict: no measurable benefit of the cold start — a near miss in its favour.** The decision rule was fixed before the RL-only run (`docs/E4_3_PLAN.md`).

| GeoQA+ held-out test (400 items, lenient scorer for every model) | Accuracy |
| --- | ---: |
| Instruct | 69.5% |
| SFT | 71.5% |
| RL-only (GRPO from Instruct) | 72.0% |
| Cold start (SFT → GRPO) | **76.8%** |

| Comparison | Δ (pts) | 95% CI | McNemar p |
| --- | ---: | --- | ---: |
| **Cold start − RL-only (primary)** | **+4.8** | **[−0.3, +10.0]** | **0.070** |
| RL-only − Instruct | +2.5 | [−1.0, +6.1] | 0.245 |
| SFT − Instruct | +2.0 | [−3.2, +7.2] | 0.493 |
| Cold start − Instruct | +7.2 | [+2.5, +12.2] | 0.002 |

- **The primary comparison misses the threshold narrowly.** The cold start is ahead by +4.8 points, but the CI just includes 0. The test detects effects of about 7 points reliably, so this is an under-powered near miss, not evidence that the two starting points are equivalent.
- **Neither stage alone helped measurably; the combination did.** SFT alone (+2.0) and RL alone (+2.5) each left the Instruct model's geometry accuracy statistically unchanged. SFT followed by GRPO beat it by +7.2 points, and by +5.5 points [+0.8, +10.3] on answers both models stated readably.
- **RL-only learned little.** Its GeoQA+ test curve is flat (69.5 → 70.5 → 69.2 → 72.0%) and its training accuracy fell, while the cold start's rose on the same prompts. It never adopted the four-tag structure, its answers grew longer, and more of its completions were truncated and therefore excluded from learning.
- **No transfer cost.** RL-only changed neither MathVista nor MMMU (drops larger than 1.4 and 5.0 points ruled out).
- **One seed per arm.** Pilot evidence only.

## 1. Design

Both runs use identical GRPO settings (`grpo:` block of `config.yaml`): the same 2,464 held-out GeoQA+ RL prompts in the same order (seed 42), 8 completions per prompt, 4 prompts per step, 120 steps, temperature 1.0, maximum 768 completion tokens with truncated completions masked, Dr. GRPO loss, no KL penalty, LR 1 × 10⁻⁵ (cosine, 10 warmup steps), and the same evaluation harness, items and batches.

| | Cold start (E4.2) | RL-only (E4.3) |
| --- | --- | --- |
| Starting policy | Instruct + E4.1 SFT adapter (trainable) | Instruct + fresh LoRA (same configuration, starts as an exact no-op) |
| Trainable parameters | 47,589,376 | 47,589,376 |
| Accuracy reward (weight 1.0) | answer in the CONCLUSION block | the same rule; free-text final answer accepted when there is no CONCLUSION block |
| Format reward (weight 0.1) | four tags in order | same rule |

**Why the lenient reward for RL-only.** The Instruct model never writes a CONCLUSION block. The strict rule would give it zero reward everywhere and GRPO would learn nothing. The lenient rule is identical to the strict one whenever a CONCLUSION block exists, so both runs are trained on the same correctness signal. For the same reason, all GeoQA+ comparisons in this report score every model with the lenient rule; for the SFT and cold-start models this gives exactly the same scores as the strict rule.

**Checks before the run.** The RL-only policy at step 0 reproduces the Instruct model's outputs exactly (20/20 identical answers and text), so the fresh adapter starts as a true no-op. The smoke test truncated 9–19% of completions at 768 tokens, below the pre-set 20% threshold for raising the limit, so the limit stayed at 768 as in E4.2.

## 2. Results

### Primary endpoint and transfer

| Benchmark | n | Instruct | SFT | Cold start | RL-only | Cold start − RL-only [95% CI] | p | RL-only − Instruct [95% CI] | p |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| GeoQA+ test (lenient) | 400 | 69.5 | 71.5 | 76.8 | 72.0 | **+4.8 [−0.3, +10.0]** | **0.070** | +2.5 [−1.0, +6.1] | 0.245 |
| MathVista testmini | 1000 | 61.4 | 61.2 | 63.3 | 61.6 | +1.7 [−1.1, +4.5] | 0.264 | +0.2 [−1.4, +1.7] | 0.899 |
| MMMU validation | 300 | 51.0 | 50.7 | 50.7 | 49.3 | +1.3 [−4.0, +7.0] | 0.724 | −1.7 [−5.0, +1.7] | 0.442 |
| MathVision test | 300 | 23.7 | 20.3 | 22.7 | 26.7 | −4.0 [−10.3, +2.0] | 0.251 | +3.0 [−1.3, +7.7] | 0.253 |

GeoQA+ CIs resample the 225 diagrams the 400 items are drawn on; the others resample items. Only the primary comparison is tested for the verdict.

- **Verdict (pre-registered rule): no measurable benefit of the cold start**, because the 95% CI contains 0. The point estimate (+4.8) and p = 0.070 lean toward a benefit; the 80%-power detectable effect is ≈ 7.3 points.
- **Transfer guardrails (RL-only − Instruct):** no detectable cost on MathVista (drops larger than 1.4 points ruled out) or MMMU (larger than 5.0 ruled out).
- **MathVision is the one benchmark where RL-only leans ahead** of the cold start (26.7 vs 22.7%; readable-only −5.7 [−11.7, +0.3], p = 0.08). Not significant; MathVision is the hardest benchmark and the one where long free-text reasoning might matter most.

### Format vs reasoning

| Comparison (GeoQA+) | Full Δ | Wins from the other model's unreadable answers | Readable-only Δ [95% CI] | p |
| --- | ---: | --- | --- | ---: |
| Cold start − RL-only | +4.8 | 7 cold-start wins, 0 RL-only wins | +3.0 [−1.8, +7.9] | 0.251 |
| RL-only − Instruct | +2.5 | 6 RL-only wins, 2 Instruct wins | +1.5 [−2.0, +5.0] | 0.488 |
| Cold start − Instruct | +7.2 | 7 cold-start wins, 0 Instruct wins | **+5.5 [+0.8, +10.3]** | **0.015** |

About a third of the cold start's lead over RL-only is readability: RL-only, like the Instruct model, leaves 3.2% of answers unreadable, the cold start none. The cold start's advantage over the original Instruct model survives the readability split.

### Learning curves

| GRPO step | 0 | 50 | 100 | 120 |
| --- | ---: | ---: | ---: | ---: |
| Cold start (step 0 = SFT) | 71.5 | 73.0 | 74.5 | 76.8 |
| RL-only (step 0 = Instruct) | 69.5 | 70.5 | 69.2 | 72.0 |

![Learning curves](figures/e4_3/fig_learning_curves.png)

The cold start improves steadily; RL-only stays within noise of its starting point until a final rise at step 120 that is itself within the CI.

### Training dynamics

![Training curves](figures/e4_3/fig_training_curves.png)

Both runs saw the same prompts in the same order, so their training metrics can be compared step by step.

| | Cold start | RL-only |
| --- | --- | --- |
| Training accuracy, first → last 25 steps (sampled) | ≈ 0.62 → ≈ 0.67 | 0.68 → 0.60 |
| Mean completion length, first → last 25 steps | 341 → 303 tokens | 421 → 449 tokens |
| Truncated completions (masked out of the loss) | 0.1% | 5.0% (rising to ≈ 8% late in training) |
| Share of zero-variance groups | 27% | 27% |
| Format reward | 0.99 | 0.00 (never wrote the four tags) |
| Seconds per step | 99 | 154 |

(Cold-start accuracy is its reward minus the 0.1 × format reward.)

- **The learning signal was not the problem:** both runs had about the same share of informative groups (73%).
- **RL-only moved in the wrong direction on the training prompts** and toward longer answers, while the cold start became more accurate and more concise.
- **Exploration was much lower for RL-only:** sampling entropy about 0.3 vs about 0.9 for the cold start (smoke tests). The Instruct model samples very confidently, so the 8 completions per prompt are more alike.
- **Truncation removed signal from RL-only only:** about one completion in 20 (late: one in 12) hit the 768-token limit and contributed nothing to the update.

## 3. Interpretation

1. **The pre-registered answer is "no measurable benefit", but the evidence leans toward the cold start.** The difference is +4.8 points with p = 0.07 on a test that detects about 7 points; one more seed per arm could move it either way. The claim the data support is that this pilot cannot exclude a benefit of roughly 0–10 points, with about 5 most likely.
2. **SFT and RL appear complementary rather than interchangeable.** Each alone left geometry accuracy statistically unchanged; together they gave a significant +7.2 points over the original model. The training dynamics suggest a mechanism: the SFT model writes structured, concise answers with higher sampling entropy, which keeps completions within the length budget and gives GRPO more varied samples to learn from. Starting from the Instruct model, long and confident answers made RL slower (154 vs 99 s per step) and less effective.
3. **RL-only never discovered the four-tag format.** The format reward (weight 0.1) never fired, because the Instruct model never produces those tags by chance; a structured answer format has to be taught (by SFT or a prompt) before RL can reinforce it.
4. **MathVision is a possible exception** worth checking: RL-only's long free-text answers lean ahead there, although not significantly.

## 4. Limitations

- **One seed per arm.** Both the E4.2 and E4.3 results are pilot evidence; the primary comparison is under-powered (detectable effect ≈ 7 points).
- **Same hyperparameters for both starting points.** The learning rate, length limit and step count were tuned for neither; RL-only might benefit from a longer completion limit or more steps. Keeping them identical was deliberate (a controlled comparison), but it means "RL-only with its own tuning" was not tested.
- **Reward parsing differs in form, not in rule.** RL-only is rewarded through the lenient parser on free text; for structured answers it is the same rule as the strict one, but free-text parsing can miss some valid answers (3.2% of RL-only's test answers were unreadable).
- **Prompt.** Neither run used an answer-format instruction in the prompt; an instruction such as "think, then answer in a CONCLUSION block" could give RL-only some of SFT's structure without fine-tuning (an E4.3 variant not run).

## 5. Next steps

1. **Replicate both arms with seeds 43 and 44** (deferred for time; it would turn this pilot into a decision).
2. **RL-only with a format instruction in the prompt**, to separate "SFT teaches structure" from "SFT teaches content".
3. **RL-only with a longer completion limit (1,024)** to remove truncation as a confound.
4. **MathVision:** check whether RL-only's lead there holds (answer extraction and length per item, as done for MathVista in E4.2).

## 6. Reproduction

```bash
OUT=/content/drive/MyDrive/MMRM/research_stage_04/outputs
python E4_2_eval.py --adapter none --tag instruct --set output_root=$OUT
python E4_2_eval.py --adapter none --tag instruct_smoke --benchmarks geoqa_test --limit 20 --set output_root=$OUT
python E4_3_cold_start.py --smoke --set output_root=$OUT
RUN=$OUT/e4_3/e4_3_rlonly_s42
python E4_3_cold_start.py --run-dir $RUN --set output_root=$OUT
python E4_2_eval.py --adapter $RUN/adapter_final --tag rlonly_s42 --set output_root=$OUT
python E4_2_eval.py --adapter $RUN/checkpoints/checkpoint-50  --tag rlonly_s42_ckpt50  --benchmarks geoqa_test --set output_root=$OUT
python E4_2_eval.py --adapter $RUN/checkpoints/checkpoint-100 --tag rlonly_s42_ckpt100 --benchmarks geoqa_test --set output_root=$OUT
python E4_3_report.py --set output_root=$OUT
```

Outputs (Google Drive, `MMRM/research_stage_04/outputs/`): RL-only run in `e4_3/e4_3_rlonly_s42/`, evaluations in `e4_2/eval/{instruct, rlonly_s42, rlonly_s42_ckpt50, rlonly_s42_ckpt100}/`, report in `e4_3/report/`.
