# E4.2 — GRPO on the LLaVA-CoT SFT checkpoint: implementation plan

As of 2026-11-29 · repo: `research_stage_04` · GPU: Colab L4 (22.5 GB)

## Goal and decision rule

By tomorrow morning we will have a one-seed pilot answering one question: **does GRPO, started from the E4.1 LLaVA-CoT SFT checkpoint, improve accuracy on held-out geometry problems, without hurting MathVista and MMMU?** The rule below is fixed now, before any result exists, so the verdict cannot be tuned after the fact.

**Primary endpoint.** Accuracy on 400 held-out GeoQA+ items. None of them was in the 50k SFT subset, and none shares an image with the RL training prompts.

**Comparison.** SFT (E4.1) vs SFT + GRPO, scored on the same items with the same harness and greedy decoding. Paired test: bootstrap 95% CI of the accuracy difference Δ, and an exact McNemar test.

| Verdict | Condition |
| --- | --- |
| RL helps (pilot) | Δ ≥ +3 pts, CI lower bound > 0, McNemar p < 0.05 |
| No measurable effect | CI contains 0 |
| RL hurts | CI upper bound < 0 |
| Helps in-domain, costs transfer | Primary passes, and on MathVista or MMMU the CI upper bound of Δ is below 0 (a confirmed drop) |

**Transfer guardrails (MathVista, MMMU).** A guardrail whose CI contains 0 is reported as "no detectable transfer cost; drops larger than |CI lower bound| are ruled out". *Revised 2026-11-29, before any GRPO result:* the earlier condition "CI lower bound below −2 pts" would have fired on noise alone, since with n = 1000 and ~12% discordant pairs the CI half-width is already ≈ ±2.1 pts (≈ ±4.5 pts for MMMU at n = 300).

With n = 400 paired items and roughly 15% discordant pairs, the smallest effect this test can detect is about 4 pts. *Revised 2026-11-29, before any GRPO result:* E4.1 showed 22–27% of items flipping between base and SFT. If GRPO vs SFT churns as much, the smallest reliably detectable effect on 400 items is about 6 pts, and somewhat more once the bootstrap resamples whole diagrams (400 items sit on 225 diagrams). Decision: keep n = 400 and report the realistic detectable effect alongside the verdict; a true 3–5 pt gain may read as "no measurable effect". One seed is pilot evidence only; the roadmap gate (three seeds, E4.2) comes after tomorrow.

## Starting point

E4.2 starts from the E4.1 LoRA adapter (`adapter_final`) and reuses most of `research_stage_04`. Facts from the code that shape this plan:

- **The SFT subset can be rebuilt exactly.** `load_sft_dataset` parses all 98,582 rows, then draws `random.Random(42).sample(examples, 50000)`. Running the same call gives the 50k SFT ids, so the other ~48.6k rows are prompts the SFT model has never seen. This holds only if all 98,582 rows parse again, i.e. every image is present.
- **Ground truth is in the data.** LLaVA-CoT kept only GPT-4o traces whose CONCLUSION matched the dataset's answer (paper, Appendix B), so the CONCLUSION of a held-out row can serve as its label after normalisation.
- **GeoQA+ is the right RL domain.** It holds 11.4k of the 100k rows (paper, Table 1). It is geometry, multiple choice, and checkable by rule, which is what the roadmap's E4.2 asks for. CLEVR and CLEVR-Math have only 0.5k rows each, too few to split. Note: the 11,364 GeoQA+ rows use only 5,998 diagrams, so dropping held-out rows that share a diagram with SFT removes many of them (see Task 1 output for the real count).
- **E4.1 evaluation is slow.** `run_inference` generates one item at a time with `max_new_tokens=1024`. On an L4, 7B decoding at batch 1 runs at roughly 15–20 tokens/s, so 1,000 items take hours. Batched generation is the first thing to build.
- **Scoring already reads `<CONCLUSION>`** (`common/scoring_logic.py`). The RL reward must call the same extraction code, so training and evaluation agree on what counts as correct.

| Reused as is | Built new for E4.2 |
| --- | --- |
| `common/config.py` (config, seeds, run dirs) | `E4_2_build_splits.py`: held-out GeoQA+ RL and test splits |
| `load_sft_dataset`, `load_mathvista`, `load_mathvision`, `load_mmmu` | `common/rewards.py` + `tests/test_rewards.py` |
| `scoring_logic.py` extraction and scorers | `common/batched_generate.py`: batched greedy eval |
| LoRA config from `config.yaml` (r 16, alpha 32, all projections) | `E4_2_eval.py`: one harness for SFT and GRPO models |
| E4.1 `adapter_final` (47.6M trainable params) | `E4_2_grpo.py`: TRL GRPO training |
| W&B project `research_stage_04` | `common/stats.py` + `E4_2_report.py`: tables, figures, verdict |

## Design decisions

We train with TRL's `GRPOTrainer` on one L4, continuing the SFT adapter itself, with the Dr. GRPO loss and no KL term. VLM-R1, EasyR1 and veRL (the roadmap's suggestions) expect vLLM and several GPUs, so they don't fit a single 22.5 GB card.

| Decision | Choice | Why |
| --- | --- | --- |
| Framework | TRL `GRPOTrainer`, `use_vllm=False`, PEFT | Runs on one GPU. Fallback: a ~250-line custom loop (Risks) |
| Starting policy | Base Qwen2.5-VL-7B + E4.1 adapter loaded with `is_trainable=True` | The initial policy is exactly the E4.1 model; no merge rounding |
| KL penalty | `beta = 0` | With PEFT, TRL builds the reference model by disabling the adapter. Here that is the base model, not SFT, so KL would pull toward the wrong model. Dr. GRPO and DAPO also drop KL |
| Loss | `loss_type="dr_grpo"`, reward scaling by std off | Roadmap requirement: removes the length and std biases of plain GRPO |
| RL prompts | Held-out GeoQA+, split by image | Never seen in SFT; geometry is verifiable by rule |
| Label | Normalised CONCLUSION of the held-out row (choice letter or number) | GPT-4o traces were filtered against the dataset answer |
| Reward | 1.0 × correct + 0.1 × format | Format = four tags once each, in order, non-empty CONCLUSION; guards against format collapse |
| Group size | `num_generations = 8` | Standard; fewer gives more all-same groups with zero signal |
| Batch | 4 completions per micro-batch × 8 accumulation = 32 completions (4 prompts) per optimizer step | Fits memory; the whole batch is generated at once |
| Lengths | `max_completion_length = 768`, `mask_truncated_completions=True`, `max_prompt_length=None` | Truncating prompts would cut image tokens. Set 768 from the measured p99 of SFT outputs (Task 1) |
| Sampling | temperature 1.0, top-p 1.0 | Exploration during RL; eval stays greedy |
| Optimiser | LR 1e-5, cosine, 10 warmup steps, grad clip 1.0, `num_iterations = 1` | Typical for LoRA GRPO; on-policy, so the PPO clip is inactive |
| Length of run | `max_steps = 200` (800 prompts); checkpoint every 25 steps to Drive | Fits overnight; final value set from the smoke test's s/step |
| Evaluation | GeoQA+ test 400 (primary), MathVista testmini 1000, MMMU val 300, MathVision 300 | Same item ids for both models |
| Seed | 42 | Matches E4.1 |

**Compute budget, to be replaced by smoke-test numbers.** GeoQA+ diagrams are small, so prompts are short. A generation batch of 32 completions × ~400 tokens at roughly 16 decode steps/s takes about 30–35 s. Backward over 32 short sequences takes about 25 s. At 60–70 s per step, 200 steps take 3.5–4 h. Batched evaluation at 16 items per batch costs about 3 s per item, so 2,000 items take 1.5–2 h per model.

## Implementation tasks for Claude Code

Nine tasks (Task 0 to Task 8), in order. Each ends with an acceptance check. Don't start the next task until the check passes.

### Ground rules

- Follow the repo's style: one script per experiment, settings in `config.yaml` overridable with `--set`, resumable outputs, run dirs under `outputs/e4_2/`.
- Check the installed library versions; don't assume an API from memory. Print `torch`, `transformers`, `trl`, `peft` versions. Check every `GRPOConfig` argument used below against `inspect.signature(GRPOConfig)` and the installed TRL source. Argument names and accepted values (for example `scale_rewards`) have changed between releases.
- Never touch E4.1 outputs. Read `adapter_final` only.

### Task 0 — Preflight (`E4_2_preflight.py`) — done

- Confirm `adapter_final` exists. Report whether the E4.1 `eval_*.jsonl` files are complete.
- Print library versions and GPU memory. Verify `GRPOConfig` accepts `loss_type="dr_grpo"`, `beta`, `num_generations`, `max_completion_length`, `mask_truncated_completions`, `steps_per_generation`, `reward_weights`, `log_completions`, and the installed form of reward scaling.
- **Accept:** the script prints a green checklist, or names exactly which argument is missing.
- *Result (TRL 1.19.0):* all required checks pass. `max_prompt_length` no longer exists (prompts are never truncated); `scale_rewards: false` resolves to `'none'`.

### Task 1 — Splits (`E4_2_build_splits.py`, `common/e4_2_data.py`)

- Rebuild the SFT ids by calling `load_sft_dataset(dataset_id, 50000, seed=42, local_image_dir)` exactly as E4.1 did, using the resolved E4.1 config. Save `data/e4_2/sft_ids.json`.
- Parse all rows again; held-out = all rows minus SFT ids. Print a histogram of the top-level image-path prefixes, then select GeoQA+ by its prefix (confirm the folder name from the histogram; don't hard-code a guess).
- Label: take the first `<CONCLUSION>` of the assistant turn and normalise it. When the question lists choices, map to a choice letter (matching "B", "(B)", "B. 5 MPa" or the option text); otherwise keep a number. Drop rows that don't parse and report how many.
- Drop held-out rows whose image path appears in the SFT subset. Group by image path, shuffle groups with seed 42, take 400 items as `geoqa_test.jsonl` and the rest as `geoqa_rl_train.jsonl`. Fields: `id`, `image`, `question`, `gt`, `choices`, `source`.
- Also record the token length of the reference traces (p50, p95, p99) to set `max_completion_length`.
- **Accept:** exactly 98,582 rows parse (as in E4.1) and the rebuilt 50,000 SFT ids equal `load_sft_dataset`'s output; 0 overlap between SFT, RL train and test (by id and by image); label parse rate ≥ 95%; 20 random items printed with their labels for a human check.
- *Result (2026-11-29, passed):* 98,582 parsed; SFT ids identical to E4.1. Held-out GeoQA+ 5,550 rows, 5,535 labelled (99.7%); 2,670 dropped for sharing a diagram with SFT. **Test 400 items on 225 diagrams; RL train 2,464 prompts on 1,366 diagrams**; all overlaps 0. Reference-trace tokens (RL split): p50 325, p95 450, p99 520. Test items cluster by diagram (~1.8 per diagram): Task 7 should bootstrap over diagrams, not items.

### Task 2 — Rewards (`common/rewards.py`, `tests/test_rewards.py`)

- `extract_conclusion(text)` reuses `scoring_logic.py`, including unterminated conclusions. `normalise_answer`, `is_correct(pred, gt, choices)`, `format_ok(text)`.
- TRL wrappers: `accuracy_reward(completions, gt, choices, **kw)` and `format_reward(completions, **kw)`. Each returns a list of floats and handles conversational completions (`[{"role": "assistant", "content": ...}]`).
- pytest cases: bare letter, "(C)", "B. 5 MPa", option text instead of letter, degree signs and units, numbers like "40" vs "40.0", missing tags, two CONCLUSION blocks, empty conclusion.
- **Accept:** all tests pass. Scoring each row's own reference trace against its label gives ≥ 98% correct (it should be ~100%).
- *Added:* independent label audit (`E4_2_label_audit.py make-page`): 50 random test items judged by hand against the diagram. Pass rule fixed before judging: 0–2 wrong passes, ≥ 3 stops.
- *Result (2026-11-29, passed):* 50 reward tests pass; reference check 100% on both splits. **Label audit: 0 wrong of 49 decidable items (1 unclear); label error rate 0%, 95% CI 0–7.3%.**

### Task 3 — Batched generation (`common/batched_generate.py`)

- Greedy, left padding (`processor.tokenizer.padding_side = "left"`), items sorted by prompt length, batch size from config (start at 16). Same chat template, image handling and `max_new_tokens=1024` as E4.1. Resumable JSONL, one line per item id.
- Extend `load_mathvista` to keep `task`, `source`, `skills` from the row's metadata, so results can be split by task and GeoQA+-sourced items can be flagged.
- **Accept**, parity check on 100 MathVista items vs the E4.1 batch-1 path: ≥ 95% identical extracted answers and accuracy within 1 pt. Print items/min for both.
- *Result (2026-11-29):* accuracy identical (60.0 vs 60.0), but only 82% identical extracted answers (14% identical text), so the 95% rule failed. Diagnosis showed the rule rested on a wrong assumption, not a bug:
  - the batched code at batch size 1 reproduces E4.1's batch-1 text on 20/20 items, and a batch-1 rerun reproduces the original E4.1 output on 100/100 (same prompt, template and image handling; batch-1 decoding is deterministic);
  - a batch of 16 identical copies of one item (no padding) gives 16 identical outputs that differ from batch-1, for all 3 items tested: batch shape alone changes bf16 GEMM arithmetic, which flips near-tied tokens in greedy decoding (often the first word after `<SUMMARY>`);
  - the interim check "≤ 2/100 differ within the first 20 characters" (8/100 observed) was mis-set: every response starts with the fixed tag `<SUMMARY> `, and the first word after it is a near-tie.
- *Revised acceptance, met:* same code path (batch-size-1 reproduction 20/20), drift proven by the no-padding shape test, accuracy within 1 pt. **Batched generation accepted.** Speed 12.3 vs 3.1 items/min (4.0×, ≈ 4.9 s/item); peak GPU 22.9 GB at batch 16 (OOM fallback halves the batch). Implication: ~18% of MathVista answers flip under numerical noise alone, so both models in every E4.2 comparison are evaluated with the same batched harness and identical batch composition (batches are formed from prompts only).

### Task 4 — One evaluation harness (`E4_2_eval.py`)

- `--adapter <path> --tag <sft|grpo_s42|...> --benchmarks geoqa_test,mathvista,mmmu,mathvision`. Writes `outputs/e4_2/eval/<tag>/eval_<bench>.jsonl` plus `scores.json`.
- GeoQA+ test is scored with `rewards.is_correct`. Other benchmarks use the existing scorers. Item subsets come from the same seed-42 sampling as E4.1, so ids match across models.
- Also record per item: response token length, whether all four tags are present, whether generation hit the token limit.
- **Accept:** run on 20 items per benchmark with the SFT adapter; scores print; rerunning skips done items.
- *Result (2026-11-29, passed):* SFT adapter, 20 items each — GeoQA+ 60%, MathVista 50%, MMMU 60%, MathVision 40% (CIs ≈ ±20 pts); GeoQA+ tags ok 100%, no answer 0% (the SFT format and the strict reward-based scorer agree). Rerun: 0 items to run on all four. A tag is bound to one adapter and one `--limit`, so limited and full runs never mix.
- *Change:* MathVision ran out of GPU memory at batch 16 (the fallback split it 8 + 8). Because a split depends on answer length, it could differ between models and change batch composition, so batch sizes are now per benchmark with headroom: GeoQA+ 16, MathVista / MMMU / MathVision 8. Each output line records the batch size it ran with; Task 7 flags items whose batch size differs between models. Estimated full evaluation per model ≈ 4 h (GeoQA+ ≈ 30 min).

### Task 5 — GRPO training (`E4_2_grpo.py`)

- Load the base model with the E4.1 dtype, attention and pixel limits. Then `PeftModel.from_pretrained(base, adapter_final, is_trainable=True)`. Check the trainable-parameter count is 47,589,376.
- Build a TRL dataset from `geoqa_rl_train.jsonl`: a conversational `prompt` with an image placeholder plus the image column, using the format the installed TRL expects for VLMs. Keep `gt` and `choices` as extra columns for the reward functions.
- `GRPOConfig` from the `grpo:` block below. Rewards `[accuracy_reward, format_reward]` with weights `[1.0, 0.1]`. Gradient checkpointing on, bf16.
- Logging every step to W&B and a local CSV: mean reward, accuracy reward, format reward, std of reward within groups, fraction of groups with zero std, mean and max completion length, clipped-completion ratio, entropy if available, grad norm, LR, seconds per step, peak GPU memory. Save sample completions every 25 steps.
- Checkpoints every 25 steps into a Drive run dir; `--run-dir` resumes the latest one, as in E4.1. Save the final adapter as `adapter_final`.
- `--smoke` flag: 5 steps, 8 prompts, `num_generations=4`.
- **Accept (smoke):** runs end to end; reward values are non-zero and vary; peak memory < 21 GB; adapter saves and reloads. Before step 1, greedy outputs on 5 test items match the SFT eval JSONL (proves the starting policy is E4.1).
- *Changes before the smoke test:* batch 2 × 16 accumulation (same 32 completions); the step-0 check compares against the Task 4 `sft_smoke` GeoQA+ outputs (same harness and batches) instead of an E4.1 file; acceptance also requires non-zero gradients, because all-truncated batches are masked and train on nothing; `log_completions: false` (TRL's W&B table cannot hold multimodal prompts and crashed the first attempt), samples are saved by the script with item id and image path.
- *Result (2026-11-30, passed):* trainable parameters 47,589,376 = adapter; step-0 policy reproduces the SFT evaluation (20/20 identical answers and text); rewards 0.44–0.66 per step; grad norm 0.040–0.059; peak GPU 19.4 GB; truncated completions 0–3%; zero-variance groups 12.5–37.5%; adapter saves and reloads. **Median 126.9 s/step** > 90 s, so the pre-registered fallback applies: **`max_steps` 120** (≈ 4.2 h, 480 prompts). One sampled caption described the wrong figure; none of the batch's other prompts had that figure, so it is a temperature-1.0 hallucination, not an image mix-up.

### Task 6 — Full run and chained eval

One notebook cell that trains, then evaluates `adapter_final` on all four benchmarks and `checkpoint-100` on GeoQA+ test only. All writes go to Drive.
- *Training result (2026-11-30, run `e4_2_grpo_s42`):* 120 steps (480 prompts, 19.5% of the RL pool) in 197.5 min (median 95 s/step), peak GPU 19.5 GB; all seven acceptance checks pass. Format reward 0.91–1.00 throughout; truncated completions in 3 of 120 steps (one completion each); zero-variance groups ≈ 27% on average (one step at 100%). Sampled training accuracy 0.62 (steps 1–25) → 0.67 (steps 101–120), within step-to-step noise (4 prompts per step at temperature 1.0); mean completion length ≈ 341 → ≈ 303 tokens.
- *Revised with `max_steps` 120:* also evaluate `checkpoint-50` on GeoQA+, so the learning curve has points at steps 0, 50, 100 and 120 (100 and 120 alone are too close). Evaluation order puts the primary endpoint first: final + checkpoints on GeoQA+, then the three transfer benchmarks.
- *SFT baseline with the E4.2 harness (2026-11-29, tag `sft`):* GeoQA+ test **71.5%** (286/400, CI 66.9–75.7; tags ok 100%, no answer 1.8%) · MathVista 61.2% (1000) · MMMU 50.7% (300) · MathVision 20.3% (300). MathVision is 5.4 pts below the E4.1 batch-1 result on the same 300 items (25.7%), more than batch drift usually explains; a paired batch-1 vs batched comparison is pending. This does not affect E4.2 validity (SFT and GRPO use the same harness), only interpretation.

### Task 7 — Statistics and report (`common/stats.py`, `E4_2_report.py`)

- `paired_bootstrap(a, b, n=10000, seed=0)` gives Δ and its 95% CI; `mcnemar_exact(b, c)` gives the two-sided binomial p. Items are joined by id; the report fails if the id sets differ.
- Writes the outputs listed under "What you will show tomorrow", plus the verdict from the pre-registered rule.
- **Accept:** SFT vs itself gives Δ = 0 and CI [0, 0]; a synthetic case with known Δ recovers it.
- *Result (2026-11-30, passed):* `tests/test_stats.py` — self-comparison gives Δ = 0, CI [0, 0] (item and diagram bootstrap); planted Δ of +5, −4, +10 pts recovered inside their CIs; diagram bootstrap wider than item bootstrap for correlated items; exact McNemar reproduces p = 0.0328. `tests/test_report_verdict.py` covers every branch of the decision rule, including "CI excludes 0 but below the +3 pt / p < 0.05 threshold" (reported as inconclusive; the original rule had no branch for it). End-to-end run on synthetic evaluation files: every accuracy and flip count matches independently computed values. The primary CI resamples diagrams (Task 1 note); the item-bootstrap CI is reported alongside.

### Task 8 — Bookkeeping

Add an E4.2 section to the README, mark E4.2 "pilot (1 seed)" in the experiment table, and add a progress-log row: date, result, the decision it informs.
- *Result (2026-11-30, done):* README has the E4.2 pipeline, results table and a progress log; E4.2 is marked "pilot (1 seed)". Seeds 43/44 (the roadmap gate) were not run because of time; E4.2 remains pilot evidence.

### `config.yaml` block to add

Names follow TRL's; adjust to the installed version in Task 0. (Added to `config.yaml` in Task 0.)

```yaml
# ── GRPO (E4.2) ──
grpo:
  sft_adapter: outputs/e4_1/<run_name>/adapter_final
  train_file: data/e4_2/geoqa_rl_train.jsonl
  test_file: data/e4_2/geoqa_test.jsonl
  num_generations: 8
  per_device_train_batch_size: 4      # completions per micro-batch
  gradient_accumulation_steps: 8      # 32 completions = 4 prompts per step
  max_completion_length: 768          # set from Task 1 p99
  max_prompt_length: null             # never truncate image tokens
  mask_truncated_completions: true
  temperature: 1.0
  top_p: 1.0
  learning_rate: 1.0e-5
  lr_scheduler_type: cosine
  warmup_steps: 10
  max_grad_norm: 1.0
  beta: 0.0
  loss_type: dr_grpo
  scale_rewards: false                # Dr. GRPO: no std normalisation
  num_iterations: 1
  epsilon: 0.2
  reward_weights: [1.0, 0.1]          # accuracy, format
  max_steps: 200
  save_steps: 25
  logging_steps: 1
  log_completions: true
  seed: 42
eval_e4_2:
  batch_size: 16
  geoqa_test: {max_samples: 400}
  mathvista: {max_samples: 1000}
  mmmu: {max_samples: 300}
  mathvision: {max_samples: 300}
```

## Evaluation and statistics

Both models are scored with the same `E4_2_eval.py` settings on the same item ids, with greedy decoding, so every difference is paired. Don't compare the batched GRPO results against the E4.1 batch-1 JSONLs. Re-evaluate SFT with the new harness.

| Benchmark | n | Role | Notes |
| --- | --- | --- | --- |
| GeoQA+ held-out test | 400 | Primary endpoint | Same domain as RL training, unseen prompts and images |
| MathVista testmini | 1000 | Near transfer guardrail | Also report the geometry task alone, and flag items whose source is GeoQA+ (overlap with LLaVA-CoT's sources) |
| MMMU validation | 300 | Far transfer guardrail | Seed-42 subset, same as E4.1 |
| MathVision test | 300 | Secondary | Hard, low accuracy at 7B; read as a trend only |

- **Effect size.** Δ = acc(GRPO) − acc(SFT) per benchmark, with a paired bootstrap 95% CI (10,000 resamples over items).
- **Test.** Exact McNemar on discordant pairs: b = right→wrong, c = wrong→right, p from Binomial(b + c, 0.5), two-sided. Only the primary endpoint is tested; the others are reported as CIs, so no multiple-comparison correction is needed.
- **Process metrics per model.** Mean response length, share of responses hitting the 1,024-token limit, share with all four tags, accuracy by response-length quartile (an early look at E4.5).
- **Learning curve.** GeoQA+ test accuracy at step 0 (SFT), step 100 and step 200.
- **Training health.** If more than 60% of groups have zero reward variance for most of the run, GRPO had little signal. Report that before reading Δ.

## Tonight's schedule

Laptop work and GPU work overlap. The SFT re-evaluation runs while Claude Code writes the GRPO script, and GRPO trains overnight. Times are estimates until the smoke test measures seconds per step.

| Time | You + Claude Code | Colab L4 GPU |
| --- | --- | --- |
| 14:00–15:30 | Tasks 0–4: preflight, splits, rewards, batched eval harness | Free: let any E4.1 job finish |
| 15:30–17:30 | Tasks 5 and 7: GRPO training script, statistics and report script | Splits + SFT eval: parity check, then 2,000 items on SFT, about 2 h |
| 17:30–18:30 | — | GRPO smoke test: 5 steps; memory, s/step, rewards; set `max_steps`. **Gate:** smoke passes, else see Risks |
| 18:30–00:30 | Overnight: nothing to do | GRPO run: 200 steps, about 4 h, then eval final + ckpt-100, about 2 h |
| Mon 08:00–09:30 | Report and prep: run `E4_2_report.py`, read flips, draft three slides | — |

Everything writes to Drive, so a disconnect costs at most 25 steps.

## What you will show tomorrow

`E4_2_report.py` writes everything into `outputs/e4_2/report/`. One command rebuilds it from the JSONLs.

| # | File | What it shows |
| --- | --- | --- |
| 1 | `verdict.md` | One line from the pre-registered rule, the primary Δ with CI and p, and the one-seed caveat |
| 2 | `results_table.md` / `.csv` | Accuracy (Wilson 95% CI) for SFT and SFT + GRPO on each benchmark, Δ with paired CI, McNemar p for the primary |
| 3 | `fig_delta_forest.png` | Δ per benchmark with its 95% CI against zero |
| 4 | `fig_training_curves.png` | Mean reward, zero-variance group share, completion length, format reward over steps |
| 5 | `fig_learning_curve.png` | GeoQA+ test accuracy at steps 0, 100, 200 |
| 6 | `fig_length.png` | Response-length distributions for both models and accuracy by length quartile |
| 7 | `flips.md` | Counts of right→wrong and wrong→right items, with three examples of each (question, both CONCLUSIONs, label) |
| 8 | `summary.json` | Every number above, plus configs, library versions and git commit |

Suggested framing for the meeting: "Does GRPO on top of LLaVA-CoT SFT improve verifiable geometry reasoning, and does any gain transfer?" Open with the decision rule, then the verdict, then the forest plot. The training curves come after, to show whether RL had signal at all.

## Risks and fallbacks

The biggest risk to tomorrow is time, not the method. Whatever gets cut, keep the 400-item primary endpoint and the paired SFT re-evaluation.

| Risk | Sign | Fallback |
| --- | --- | --- |
| TRL's VLM + PEFT path fails | Smoke test still broken after 60 min of debugging | Switch to a custom loop: sample 8 completions with `generate` under `no_grad`, compute rewards and Dr. GRPO advantages (reward minus group mean), then backprop the token log-probs one completion at a time. About 250 lines; same rewards and logging |
| Too slow | Smoke test > 90 s/step | Lower `max_steps` to 120, then `max_completion_length` to 512. Don't shrink the primary test set |
| Out of memory | OOM in backward | `per_device_train_batch_size` 2 with accumulation 16; lower `max_pixels` for GeoQA+ (its diagrams are small) |
| No learning signal | Zero-variance groups > 60% | Pre-filter prompts by SFT pass rate over 4 samples, keeping 1–3 correct; this is also E4.7's difficulty score |
| Reward hacking or format drift | Format reward falls; length climbs to the cap | Inspect saved completions; keep `mask_truncated_completions`; report it as a finding |
| Wrong labels | Reference-trace check below 98% in Task 2 | Fix the normaliser before any training |
| Colab disconnect | Session ends overnight | Checkpoints and eval JSONLs on Drive; rerun with `--run-dir` to resume. Keep the tab open unless your plan allows background execution |
| Flat reward after 100 steps | Learning curve flat | That is the result: "no measurable effect at this budget". Report it; try LR 2e-5 in the next run, not tonight |

## After tomorrow

The pilot turns into the roadmap's E4.2/E4.3 gate with four more runs, all on the same splits and harness:

1. Seeds 43 and 44 of the same GRPO run: three seeds, with the spread of Δ reported (E4.2 gate).
2. GRPO from the base model with the same rewards (E4.3: how much of the gain is the cold start).
3. GRPO from an SFT run on the same 50k with the four tags removed (does LLaVA-CoT's rigid structure help or hurt RL?).
4. Caption swap: replace the model's CAPTION with a reference description and let it continue, before and after RL, to split errors into perception and reasoning (feeds E5.2 and E5.3).
