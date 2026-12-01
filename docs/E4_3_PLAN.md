# E4.3 — Cold start vs RL-only: plan

As of 2026-11-30 · repo: `research_stage_04` · GPU: Colab L4 (22.5 GB) · one seed (42), like the E4.2 pilot

## Question and decision rule

**Question.** Is the SFT cold start needed? Compare GRPO started from the E4.1 SFT checkpoint ("cold start", the E4.2 run `grpo_s42`) with the same GRPO started directly from the Instruct model ("RL-only").

E4.1 and E4.2 found that SFT alone did not change accuracy (GeoQA+ +2.0 points over Instruct, not significant) while SFT + GRPO beat the Instruct model by +7.2 points. E4.3 asks whether the RL stage would have achieved that without SFT.

**Primary endpoint.** GeoQA+ held-out test (the same 400 items on 225 diagrams as E4.2), scored with the **lenient** rule for every model, because the RL-only model may answer in free text (`common/rewards.is_correct_lenient`: identical to the strict rule whenever a CONCLUSION block exists).

**Primary comparison.** Δ = acc(cold start) − acc(RL-only), paired over items; 95% CI by bootstrap over diagrams; exact McNemar test.

| Verdict | Condition |
| --- | --- |
| Cold start helps | Δ ≥ +3 pts, CI lower bound > 0, McNemar p < 0.05 |
| Positive but below threshold (inconclusive) | CI lower bound > 0, but Δ < +3 pts or p ≥ 0.05 |
| No measurable benefit of the cold start | CI contains 0 |
| RL-only is better | CI upper bound < 0 |

**Secondary comparisons** (reported with CIs, not tested for the verdict):

- RL-only − Instruct on GeoQA+: does RL alone improve the Instruct model?
- Transfer guardrails: RL-only − Instruct on MathVista and MMMU, worded as in E4.2 ("confirmed drop" only if the CI upper bound < 0; otherwise "drops larger than |CI lower| are ruled out"). MathVision: trend only.
- Format vs reasoning: the readability split (fixed / broken via extraction, readable-only Δ) for both comparisons, as in E4.2.
- Process: whether RL-only adopts any structure (tags), answer length, truncation, training curves of both runs, GeoQA+ learning curve at steps 0, 50, 100, 120.

**Power.** With ~25% of items flipping between models, the smallest effect detectable with 80% power on 400 items is ≈ 7 points (E4.2). A true cold-start benefit of 3–5 points may read as "no measurable benefit". One seed: pilot evidence only.

## Design

Everything not listed here is identical to the E4.2 seed-42 run (`grpo:` block of `config.yaml`): RL prompts and their order, 8 completions per prompt, 32 completions per step, temperature 1.0, max 768 completion tokens with truncated completions masked, Dr. GRPO loss, β = 0, LR 1 × 10⁻⁵ cosine with 10 warmup steps, 120 steps, seed 42, same evaluation harness and batches.

| Item | Cold start (E4.2) | RL-only (E4.3) |
| --- | --- | --- |
| Starting policy | Instruct + E4.1 adapter (trainable) | Instruct + **fresh** LoRA (same r 16, α 32, targets, dropout 0); LoRA B = 0, so step 0 = Instruct exactly |
| Trainable parameters | 47,589,376 | 47,589,376 |
| Accuracy reward (weight 1.0) | strict: answer in the CONCLUSION block | **lenient**: strict rule if a CONCLUSION exists, else the final answer read from free text |
| Format reward (weight 0.1) | four tags in order | same rule and weight (≈ 0 unless the model starts writing tags) |
| Step-0 check | reproduces the SFT evaluation | reproduces an Instruct evaluation of 20 GeoQA+ items (same batches), compared with the lenient rule |

**Why lenient for RL-only.** The Instruct model never writes a CONCLUSION block; the strict rule would give every completion 0 reward and GRPO would have no signal. For completions that do have a CONCLUSION, both rules are identical, so the two runs train on the same correctness signal.

**Pre-set fallback.** The Instruct model writes longer answers (481 tokens mean on GeoQA+, greedy). If the smoke test truncates more than 20% of completions at 768 tokens, `max_completion_length` is raised to 1024 for E4.3 and the difference is reported.

## Tasks

1. **Code.** `E4_2_grpo.py` gains `--init {sft,instruct}` and `--reward {strict,lenient}`; `E4_3_cold_start.py` runs it with `--init instruct --reward lenient` and E4.3 run names; `E4_3_report.py` builds the comparison and verdict. *Accept:* unit tests pass; CPU end-to-end test with a tiny model.
2. **Step-0 reference.** `E4_2_eval.py --adapter none --tag instruct_smoke --benchmarks geoqa_test --limit 20` (≈ 3 min).
3. **Smoke test** (5 steps). *Accept:* trainable parameters 47,589,376; step-0 policy reproduces `instruct_smoke` (20/20 identical answers under the lenient rule); rewards non-zero and varying; gradients flow; peak GPU < 21 GB; truncated share reported (fallback above).
   - *Result (2026-11-30, passed):* all seven checks; step-0 policy reproduces `instruct_smoke` (20/20 identical answers and text); trainable parameters 47,589,376; peak GPU 19.4 GB. Truncated completions 9–19% per step (mean 12%), below the 20% fallback threshold, so `max_completion_length` stays 768 (identical to E4.2). Compared with the E4.2 smoke test: 160 vs 127 s/step, completions ≈ 550 vs ≈ 380 tokens, entropy 0.28–0.34 vs 0.9–1.0, format reward 0 (no tags). Full run ≈ 5.3 h.
4. **Full run** (120 steps, ≈ 3.5–4.5 h) and evaluation of the final adapter on all four benchmarks plus checkpoints 50 and 100 on GeoQA+ (≈ 5 h).
5. **Report** (`E4_3_report.py`) and write-up (`docs/E4_3_COLD_START.md`); README row and progress log.
   - *Result (2026-12-01):* **No measurable benefit of the cold start** (pre-registered rule): GeoQA+ cold start 76.8% vs RL-only 72.0%, Δ +4.8 [−0.3, +10.0], p = 0.070 (detectable effect ≈ 7.3 pts). RL-only − Instruct +2.5 [−1.0, +6.1]; cold start − Instruct +7.2 [+2.5, +12.2]; no transfer cost. Full write-up: `docs/E4_3_COLD_START.md`.
