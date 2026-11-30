# E4.2 — GRPO on the LLaVA-CoT SFT checkpoint: pilot report

Stage 4 (RL post-training), experiment E4.2 · Qwen2.5-VL-7B-Instruct + E4.1 LoRA adapter · single NVIDIA L4 (Colab) · one seed (42) · as of 2026-11-30

## Summary

**Question.** Does reinforcement learning with verifiable rewards (GRPO), started from the E4.1 LLaVA-CoT SFT checkpoint, improve accuracy on held-out geometry problems without hurting general benchmarks?

**Answer for this pilot: yes, by the pre-registered rule — with a margin that is real but thin.** The decision rule was fixed before training (`docs/E4_2_PLAN.md`), and all three conditions for "RL helps" are met:

| Benchmark (n) | Role | SFT | SFT + GRPO | Δ, 95% CI | McNemar p |
| --- | --- | ---: | ---: | --- | ---: |
| GeoQA+ held-out test (400) | **Primary** | 71.5% | **76.8%** | **+5.2** [+0.3, +10.3] | **0.046** |
| MathVista testmini (1000) | Guardrail | 61.2% | 63.3% | +2.1 [−0.4, +4.5] | (not tested) |
| MMMU validation (300) | Guardrail | 50.7% | 50.7% | 0.0 [−5.0, +5.3] | (not tested) |
| MathVision test (300) | Secondary | 20.3% | 22.7% | +2.3 [−3.0, +7.7] | (not tested) |

- **In-domain gain.** On 400 unseen geometry problems (none of their diagrams seen in SFT or RL training), GRPO answered 61 items correctly that SFT got wrong and lost 40 that SFT got right: a net +5.2 points, about one in five SFT errors removed. The CI resamples whole diagrams, because the 400 items sit on 225 diagrams.
- **No transfer cost.** On MathVista and MMMU accuracy did not fall; MathVista even trends upward. A MathVista drop larger than 0.4 points and an MMMU drop larger than 5.0 points are ruled out. An exploratory breakdown shows the MathVista trend is not only in-domain: about a third of it comes from GeoQA+-sourced items, and the largest part from visual question answering (§3).
- **Steady learning curve.** GeoQA+ test accuracy rose monotonically: 71.5% (SFT) → 73.0% (step 50) → 74.5% (step 100) → 76.8% (step 120), with no sign of a plateau.
- **Shorter answers.** GRPO answers are 7–15% shorter on every benchmark while the four-part format stayed intact (≥ 99% of answers well-formed).
- **Caution.** The result rests on one training seed. The lower CI bound (+0.3) and p (0.046) sit just inside the thresholds, and the observed effect is below the smallest effect this test detects reliably (≈ 7 points). Effects that pass a test with this little power tend to be overestimated. Two more seeds are needed before this is a finding rather than a pilot result.

## 1. Context: where E4.2 starts

E4.1 fine-tuned Qwen2.5-VL-7B-Instruct with LoRA on 50,000 LLaVA-CoT examples. It changed the response format to four tagged stages (SUMMARY → CAPTION → REASONING → CONCLUSION) but produced no measurable accuracy change against the Instruct model (`docs/E4_1_SFT.md`). E4.2 asks whether RL on top of that checkpoint can turn the structured format into better reasoning, using rewards that a rule can check.

## 2. Method, step by step

The work was split into eight tasks, each with an acceptance check that had to pass before the next one started. All decisions marked *pre-registered* were written into `docs/E4_2_PLAN.md` before any GRPO result existed.

### Step 0 — Preflight (`E4_2_preflight.py`)

A read-only check of everything the experiment depends on: library versions (TRL 1.19.0, transformers 5.22.1, PEFT 0.21.2), the E4.1 adapter (base model, LoRA rank and target modules, 47,589,376 parameters counted from the file), completeness of the E4.1 evaluation files, and every key of the GRPO configuration against the installed TRL. This caught one API change before any training: the installed TRL no longer has `max_prompt_length` (it never truncates prompts, which is what we wanted, since truncation would cut image tokens).

### Step 1 — Data splits (`E4_2_build_splits.py`)

**RL domain.** GeoQA+ geometry, the largest verifiable, multiple-choice subset of LLaVA-CoT (11,364 rows).

1. The exact 50,000-row SFT subset of E4.1 was rebuilt (same loader, seed 42) and checked id-for-id against E4.1's own sampling; all 98,582 rows parse, as in E4.1.
2. Held-out rows = rows not used in SFT. Of 5,550 held-out GeoQA+ rows, 5,535 (99.7%) received a label.
3. **Labels** come from the reference answer's CONCLUSION, mapped to a choice letter (handles "B", "B. 50°", or the option value written out). Rows whose stated letter and value contradict each other were dropped.
4. **Leakage control.** GeoQA+ reuses diagrams across several questions (11,364 questions on 5,998 diagrams). Every held-out row whose diagram also appears in the SFT subset was dropped (2,670 rows), and the remaining rows were split by diagram.

| Split | Items | Diagrams |
| --- | ---: | ---: |
| RL training prompts | 2,464 | 1,366 |
| Test (primary endpoint) | 400 | 225 |

No item and no diagram is shared between SFT, RL training and test.

### Step 2 — Rewards and label audit (`common/rewards.py`, `E4_2_label_audit.py`)

- **Accuracy reward (weight 1.0):** 1 if the answer in the last `<CONCLUSION>` block names the correct option. No CONCLUSION block, hedged answers ("A or B"), and answers whose letter contradicts their own stated value all score 0. The test-set scorer uses the identical rule.
- **Format reward (weight 0.1):** 1 if the four tags each appear once, in order, with a non-empty CONCLUSION.
- 50 unit tests cover answer forms, units, LaTeX, number formats, hedging and tag errors.
- **Independent label audit.** 50 random test items were judged by hand against their diagrams (pass rule fixed beforehand: at most 2 wrong). Result: **0 wrong of 49 decidable items** (1 unclear); label error rate 0%, 95% CI 0–7.3%.

### Step 3 — Batched evaluation (`common/batched_generate.py`)

Evaluation one item at a time (as in E4.1) would take ~4 hours per model per benchmark set, so a batched greedy decoder was built and checked against the E4.1 path on 100 MathVista items:

- Accuracy identical (60.0% vs 60.0%), 4.0× faster.
- Individual answers differ on 18% of items. A diagnosis showed this is numerical, not a bug: the batched code at batch size 1 reproduces E4.1 exactly (20/20), and a batch of 16 identical copies of one item (no padding at all) produces 16 identical outputs that differ from the single-item output. GPU arithmetic in bf16 depends on batch size, and greedy decoding flips near-tied tokens.
- **Consequence for the design:** every comparison in E4.2 uses the same batched harness with identical batch composition for both models (batches are formed from the prompts only), and the report checks that no item ran with a different batch size in the two models (none did).

### Step 4 — Evaluation harness and SFT baseline (`E4_2_eval.py`)

One script evaluates every model on four benchmarks with the same items (seed-42 subsets), prompt, decoding (greedy, up to 1,024 tokens), image cap (≈ 1 MP) and scorers, and records answer length, truncation and tag correctness per item. The SFT model was re-evaluated with this harness to give the paired baseline (GeoQA+ 71.5%, MathVista 61.2%, MMMU 50.7%, MathVision 20.3%).

### Step 5 — GRPO training script and smoke test (`E4_2_grpo.py`)

| Setting | Value | Reason |
| --- | --- | --- |
| Framework | TRL `GRPOTrainer`, single GPU, no vLLM | Fits one 22.5 GB L4 |
| Starting policy | Instruct + E4.1 adapter, adapter trainable | Step 0 is exactly the E4.1 model (verified, below) |
| Loss | Dr. GRPO, no reward std scaling | Removes the length and difficulty biases of plain GRPO |
| KL penalty | none (β = 0) | With PEFT, TRL's reference model would be the Instruct model, not SFT |
| Group size | 8 completions per prompt | |
| Batch | 32 completions = 4 prompts × 8 per optimizer step | 2 × 16 accumulation, for memory |
| Sampling | temperature 1.0, top-p 1.0, max 768 tokens | 768 > p99 of reference answers (520 tokens) |
| Truncated completions | masked out of the loss | No reward for unfinished answers |
| Optimiser | LR 1 × 10⁻⁵, cosine, 10 warmup steps, grad clip 1.0 | |
| Steps | 120 (480 prompts, 19.5% of the RL pool) | Pre-registered fallback: the smoke test measured 127 s/step (> 90 s) |

**Smoke test (5 steps) checks, all passed:** trainable parameters equal the adapter (47,589,376); before training, the trainable policy reproduces the SFT evaluation exactly (20/20 identical answers and text); rewards are non-zero and vary; gradients flow; peak GPU memory 19.4 GB; the saved adapter reloads.

### Step 6 — Training and evaluation run

Training took 197.5 minutes (median 95 s per step, peak GPU 19.5 GB). The final adapter and checkpoints at steps 50 and 100 were evaluated with the harness from Step 4.

![Training curves](figures/e4_2/fig_training_curves.png)

- **Learning signal was present throughout:** on average 27% of prompt groups had identical rewards for all 8 completions (and so contributed no gradient), well below the 60% level the plan treated as "no signal"; only 10 of 120 steps exceeded it.
- **No reward hacking:** the format reward stayed at 0.91–1.00 (mean 0.99) and only 3 of 120 steps contained a truncated completion.
- **Training reward** (sampled at temperature 1.0, 4 new prompts per step, so very noisy) rose slightly: 0.72 in the first 25 steps vs 0.77 in the last 25.
- **Completion length** fell from about 341 to about 303 tokens.

### Step 7 — Statistics and pre-registered verdict (`common/stats.py`, `E4_2_report.py`)

- Paired comparison on identical items; Δ = accuracy(GRPO) − accuracy(SFT).
- 95% CI by bootstrap (10,000 resamples); for GeoQA+ the bootstrap resamples **diagrams**, because questions about the same diagram are correlated.
- Exact McNemar test on the primary endpoint only (the guardrails are reported as CIs, so no multiple-comparison correction is needed).
- **Decision rule (pre-registered):**

| Verdict | Condition |
| --- | --- |
| RL helps (pilot) | Δ ≥ +3 pts, CI lower bound > 0, McNemar p < 0.05 |
| No measurable effect | CI contains 0 |
| RL hurts | CI upper bound < 0 |
| Helps in-domain, costs transfer | Primary passes, and MathVista or MMMU has CI upper bound < 0 |

## 3. Results

### Primary endpoint and guardrails

| Benchmark | n | SFT (95% CI) | GRPO (95% CI) | Δ | Δ 95% CI | CI method | Right→wrong | Wrong→right | McNemar p |
| --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: | --- |
| GeoQA+ test | 400 | 71.5 [66.9, 75.7] | 76.8 [72.4, 80.6] | +5.2 | [+0.3, +10.3] | diagrams | 40 | 61 | **0.046** |
| MathVista | 1000 | 61.2 [58.1, 64.2] | 63.3 [60.3, 66.2] | +2.1 | [−0.4, +4.5] | items | 68 | 89 | (0.110) |
| MMMU | 300 | 50.7 [45.0, 56.3] | 50.7 [45.0, 56.3] | 0.0 | [−5.0, +5.3] | items | 34 | 34 | (1.000) |
| MathVision | 300 | 20.3 [16.2, 25.2] | 22.7 [18.3, 27.7] | +2.3 | [−3.0, +7.7] | items | 30 | 37 | (0.464) |

The item-level bootstrap for GeoQA+ gives [+0.5, +10.0], almost the same as the diagram-level interval.

![Δ per benchmark](figures/e4_2/fig_delta_forest.png)

**Verdict: RL helps (pilot).** Δ = +5.2 ≥ +3, CI lower bound +0.3 > 0, p = 0.046 < 0.05; neither guardrail shows a confirmed drop.

### Learning curve

| GRPO step | 0 (SFT) | 50 | 100 | 120 |
| --- | ---: | ---: | ---: | ---: |
| GeoQA+ test accuracy | 71.5% | 73.0% | 74.5% | 76.8% |

![Learning curve](figures/e4_2/fig_learning_curve.png)

The checkpoints are evaluated on the same items, so the points are correlated and their individual CIs overlap; the steady rise is consistent with a real training effect rather than a single lucky checkpoint, and the curve had not flattened by step 120.

### Response length and format

| Mean answer length (tokens) | SFT | GRPO | Change |
| --- | ---: | ---: | ---: |
| GeoQA+ test | 355 | 307 | −13% |
| MathVista | 259 | 240 | −8% |
| MMMU | 336 | 290 | −14% |
| MathVision | 389 | 329 | −15% |

Well-formed four-tag answers: 99–100% for both models on every benchmark; answers hitting the 1,024-token limit: ≤ 1%.

![Length](figures/e4_2/fig_length.png)

On GeoQA+, GRPO is more accurate in every length quartile (SFT 80 / 78 / 69 / 58% from shortest to longest, GRPO 89 / 80 / 73 / 65%). Within each model, longer answers are less often correct; this mainly reflects harder problems getting longer answers, not that length causes errors. Whether shorter reasoning is better reasoning is the subject of E4.5.

### MathVista by source and task (exploratory)

Where does MathVista's net change of +21 items (+2.1 points) come from? MathVista's own metadata records each item's source dataset and task. This breakdown was decided after the main result: the CIs are item-bootstrap and descriptive, without multiplicity correction.

| Subset | n | SFT | GRPO | Δ (pts) | 95% CI | Right→wrong | Wrong→right | Net items | McNemar p |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| GeoQA+-sourced | 62 | 43.5 | 54.8 | +11.3 | [−1.6, +24.2] | 5 | 12 | +7 | 0.143 |
| not GeoQA+-sourced | 938 | 62.4 | 63.9 | +1.5 | [−1.0, +3.9] | 63 | 77 | +14 | 0.272 |
| Task: geometry problem solving | 208 | 52.9 | 57.7 | +4.8 | [−1.4, +11.1] | 17 | 27 | +10 | 0.174 |
| Task: visual question answering | 179 | 44.1 | 52.5 | **+8.4** | **[+3.4, +13.4]** | 4 | 19 | **+15** | **0.003** |
| Task: math word problem | 186 | 71.5 | 72.6 | +1.1 | [−4.8, +7.0] | 14 | 16 | +2 | 0.856 |
| Task: figure question answering | 269 | 69.9 | 68.4 | −1.5 | [−6.3, +3.3] | 23 | 19 | −4 | 0.644 |
| Task: textbook question answering | 158 | 64.6 | 63.3 | −1.3 | [−6.3, +3.8] | 10 | 8 | −2 | 0.815 |

The five task rows partition all 1,000 items; the GeoQA+-sourced items are part of geometry problem solving.

- **In-domain items gain most per item, but too few to be conclusive.** GeoQA+-sourced items improve by +11.3 points (+7 net items), the largest per-item gain, as expected from the training domain; with n = 62 the CI still includes 0. Seven of the +10 net items in geometry problem solving are GeoQA+-sourced, so the other 146 geometry items contribute only +3.
- **The largest gain is outside the training domain.** Visual question answering gains +8.4 points (+15 net items, 19 vs 4 flips), the only subset whose CI excludes 0; p = 0.003 also passes a Bonferroni threshold for 7 subsets (0.007). The mechanism is unknown. One explanation that has not been ruled out is mundane: GRPO writes shorter answers with cleaner conclusions, so more of its answers may be *read* correctly by the scorer rather than *reasoned* correctly. This should be checked (answer-extraction failures per model in this subset) before it is reported as transfer.
- **The other tasks are unchanged** (figure QA, textbook QA, math word problems: −1.5 to +1.1 points).

### Examples of changed answers (GeoQA+ test)

GRPO fixed (SFT wrong → GRPO right):

- Rhombus with AC = 24 and AB = 13; area? SFT: A (60); GRPO: **B (120)**, correct.
- Square inscribed in a circle, P on arc AB; ∠BPC? SFT: D (90°); GRPO: **B (45°)**, correct.

GRPO broke (SFT right → GRPO wrong):

- Right triangle, AC = 3, AB = 5; cos B? SFT: **D (4/5)**, correct; GRPO: C (3/5) — the sine instead of the cosine.

The full lists are in `outputs/e4_2/report/flips.md`.

## 4. Interpretation

1. **A small RL budget moved in-domain accuracy.** On top of the SFT checkpoint, 480 RL prompts with a binary correctness reward improved held-out geometry accuracy by about 5 points. This is not a direct "SFT vs RL" comparison: E4.1 measured SFT on MathVista, MMMU and MathVision (no change there), while the GeoQA+ test cannot score the Instruct model, whose answers lack the CONCLUSION block the strict scorer requires. On MathVista, where both comparisons exist, neither SFT (0.0) nor GRPO (+2.1, CI includes 0) produced a significant change. How much of the GeoQA+ gain needs the SFT start is the question of E4.3.
2. **The gain does not come at a cost elsewhere.** MathVista and MMMU are unchanged within their CIs; MathVista trends upward (+2.1). The exploratory breakdown shows this trend has two parts: in-domain geometry (GeoQA+-sourced items, +7 net items, not significant on 62 items) and, unexpectedly, visual question answering (+15 net items, the only significant subset). Until the VQA gain is checked for an answer-extraction effect, the safe statement is "no transfer cost", not "positive transfer".
3. **Shorter answers, not longer.** Unlike reports of RL lengthening reasoning ("aha moments"), answers became shorter here. With Dr. GRPO the loss has no built-in length preference, so the shortening is what the reward favoured: more concise traces that more often end in the right answer.
4. **How much to trust it.** The primary test passes, but narrowly, with one seed and an effect smaller than the test's 80%-power detectable effect (≈ 7.2 points). Under these conditions the true effect is likely smaller than +5.2 (a significant result from a low-power test is biased upward). The monotone learning curve and the absence of any guardrail cost make a real but modest effect the most plausible reading.

## 5. Deviations from the original plan

All were decided and recorded before any GRPO result existed.

| Original | Changed to | Why |
| --- | --- | --- |
| Transfer cost if a guardrail's CI lower bound < −2 pts | Cost only if CI upper bound < 0 (confirmed drop) | The original would have fired on noise alone (CI half-width ≈ ±2.1 pts at n = 1000) |
| No rule for "CI excludes 0 but Δ < 3 pts or p ≥ 0.05" | Reported as "inconclusive" | Gap in the original table (not triggered) |
| Item bootstrap | Diagram bootstrap for GeoQA+ | 400 test items share 225 diagrams |
| 200 steps, batch 4 × 8 | 120 steps (pre-set fallback for > 90 s/step), batch 2 × 16 | Measured speed; memory |
| Checkpoint 100 for the learning curve | Checkpoints 50 and 100 | 100 and 120 alone are too close |
| Batched evaluation accepted if ≥ 95% identical answers | Accepted after a diagnosis proved the differences numerical | The 95% assumption was wrong for bf16 batched decoding |
| Detectable effect ≈ 4 pts | ≈ 6–7 pts | Observed answer churn between models is 22–27%, not 15% |

## 6. Limitations

- **One seed.** Variation between RL runs is not measured.
- **Small, single-domain RL budget.** 480 prompts from one dataset; LoRA only; one learning rate.
- **Labels from reference answers.** Validated by a 49-item hand audit (0 errors), but not checked against original GeoQA+ annotations.
- **Benchmark subsets.** MMMU and MathVision use 300-item seeded subsets (wider CIs); MMMU questions with several images use the first image. The MathVista source/task breakdown is exploratory (decided after the main result, small subsets).
- **Evaluation noise.** About 18% of answers flip under batch-size changes alone; both models are evaluated identically, so this adds noise but not bias.
- **Absolute numbers** differ from published ones (no answer-format prompt, rule-based extraction, 1 MP image cap); comparisons within Stage 4 are fair.

## 7. Next steps

1. **Seeds 43 and 44** of the same run, same splits and harness, to turn the pilot into the roadmap's E4.2 gate and measure run-to-run spread.
2. **Check the MathVista VQA gain** (+8.4 points, exploratory): compare answer-extraction failures and answer lengths of the two models on these 179 items, and read the 19 items GRPO fixed. If it holds, test it on a second VQA benchmark before calling it transfer.
3. **E4.3: GRPO from the Instruct model directly.** Since SFT gave no accuracy gain, this tests whether SFT before RL is worth doing at all.
4. **Longer training or a higher learning rate** (2 × 10⁻⁵): the learning curve had not flattened at step 120.
5. **E4.5:** use the length shift observed here as a starting point for the accuracy-versus-reasoning-length audit.

## 8. Reproduction

```bash
OUT=/content/drive/MyDrive/MMRM/research_stage_04/outputs
pip install "trl==1.19.0" "transformers==5.22.1"
python E4_2_preflight.py --set output_root=$OUT
python E4_2_build_splits.py --assume-images-present
python setup.py --only-prefix geoqa+ --image-out-dir /content/drive/MyDrive/MMRM/research_stage_04/data/llava_cot_images
python -m pytest tests/ -q
python E4_2_eval.py --adapter $OUT/e4_1/e4_1_sft_baseline_20261127_191312/adapter_final --tag sft --set output_root=$OUT
python E4_2_grpo.py --run-dir $OUT/e4_2/e4_2_grpo_s42 --set output_root=$OUT
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/adapter_final --tag grpo_s42 --set output_root=$OUT
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/checkpoints/checkpoint-50  --tag grpo_s42_ckpt50  --benchmarks geoqa_test --set output_root=$OUT
python E4_2_eval.py --adapter $OUT/e4_2/e4_2_grpo_s42/checkpoints/checkpoint-100 --tag grpo_s42_ckpt100 --benchmarks geoqa_test --set output_root=$OUT
python E4_2_report.py --set output_root=$OUT
```

Outputs (Google Drive, `MMRM/research_stage_04/`):

- Splits and label audit: `data/e4_2/`
- GRPO run (adapter, checkpoints, training log, samples): `outputs/e4_2/e4_2_grpo_s42/`
- Evaluations: `outputs/e4_2/eval/{sft, grpo_s42, grpo_s42_ckpt50, grpo_s42_ckpt100}/`
- Report (verdict, tables, figures, flips, all numbers): `outputs/e4_2/report/`
