# E4.1 — Supervised fine-tuning on LLaVA-CoT: report

Stage 4 (RL post-training), experiment E4.1 · Qwen2.5-VL-7B-Instruct · single NVIDIA L4 (Colab) · as of 2026-11-29

## Summary

**Question.** Does LoRA supervised fine-tuning (SFT) on structured chain-of-thought data (LLaVA-CoT) improve Qwen2.5-VL-7B-Instruct on visual math and multidisciplinary reasoning? E4.1 is also the starting checkpoint and the reference point for every RL experiment in Stage 4.

**Answer: no measurable change in accuracy.** On all three benchmarks the SFT model scores the same as the Instruct model it started from, within tight confidence intervals:

| Benchmark (n) | Instruct (before SFT) | After SFT | Δ = SFT − Instruct, 95% CI | McNemar p |
| --- | ---: | ---: | --- | ---: |
| MathVista testmini (1000) | 61.8% | 61.8% | **0.0** [−2.9, +2.9] | 1.00 |
| MathVision test, subset (300) | 26.7% | 25.7% | **−1.0** [−6.7, +5.0] | 0.82 |
| MMMU validation, subset (500) | 51.2% | 50.0% | **−1.2** [−5.8, +3.4] | 0.67 |

- **SFT changed the form of the answers, not their accuracy.** The fine-tuned model reliably answers in the four-stage LLaVA-CoT format (SUMMARY → CAPTION → REASONING → CONCLUSION), and its MathVista answers are about 60% longer. On MathVista the result rules out any effect larger than about ±3 points.
- **Many answers change, but they cancel out.** 22–27% of items flip between the two models, in both directions in roughly equal numbers. SFT changes *which* questions are answered correctly, not *how many*.
- **What this means for Stage 4.** The SFT checkpoint is a sound starting point for RL: it has the structured format that a rule-based reward can read, and it has lost no accuracy. But SFT provides no accuracy head start, which makes the planned comparison against RL started directly from the Instruct model (E4.3) important.

## 1. Setup

### Model and fine-tuning method

| Item | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-VL-7B-Instruct` (8.3B parameters), bfloat16, SDPA attention |
| Method | LoRA, rank 16, α 32, dropout 0, on all attention and MLP projections (`q, k, v, o, gate, up, down`) |
| Trainable parameters | 47,589,376 (0.57% of the model) |
| Image resolution cap | `max_pixels` = 1280 × 28 × 28 ≈ 1.0 MP, i.e. at most 1,280 visual tokens per image |
| Loss | Cross-entropy on the assistant's answer only (prompt and image tokens masked) |

### Training data

| Item | Value |
| --- | --- |
| Dataset | `Xkev/LLaVA-CoT-100k`: 98,582 image–question pairs with GPT-4o reasoning traces in the four-tag format |
| Used for SFT | 50,000 examples, sampled uniformly with seed 42 |
| Image sources | COCO 33%, ChartQA 17%, AI2D 12%, GeoQA+ 12%, ScienceQA 6%, Visual Genome, OCR-VQA, DocVQA, GQA, TextVQA, CLEVR and others |
| Turns | First question–answer exchange of each conversation (a third of the rows are multi-turn; later turns are not used) |

### Training configuration

| Hyperparameter | Value |
| --- | --- |
| Epochs / steps | 1 epoch, 3,125 optimizer steps |
| Batch | 1 per device × 16 gradient accumulation = effective batch 16 |
| Learning rate | 2 × 10⁻⁵, cosine schedule, 93 warmup steps (3%) |
| Weight decay / gradient clipping | 0.01 / 1.0 |
| Max sequence length | 2,048 tokens |
| Memory | Gradient checkpointing, bf16 |
| Seed | 42 |

Training took about 21.5 GPU-hours on one L4 (≈ 25 s per step). Because Colab sessions end after 24 hours, the run was split into two sessions: the second resumed from the step-2,500 checkpoint. The resume was verified: the first loss logged after resuming (0.7697 at epoch 0.816) matches the value logged at the same step in the first session (0.7698).

### Training loss

| Epoch | 0.016 | 0.032 | 0.048 | 0.08 | 0.16 | 0.32 | 0.48 | 0.64 | 0.80 | 0.96 | 0.992 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loss | 1.377 | 0.997 | 0.844 | 0.804 | 0.785 | 0.781 | 0.768 | 0.761 | 0.754 | 0.764 | 0.767 |

![Training loss](figures/e4_1/fig_training_loss.png)

*The 11 logged values from the table above, joined by straight lines; nothing is interpolated or smoothed. The dotted line marks where the second Colab session resumed from the step-2,500 checkpoint.*

The loss falls quickly in the first 5% of training and then stays almost flat around 0.76–0.78. That pattern fits a model that learns the output *format* early and then has little left to learn from the content. Gradient norms stayed around 0.5–0.7 with a few isolated spikes; there was no sign of instability.

## 2. Evaluation protocol

Both models (the Instruct model with no adapter, and the SFT model) were evaluated with exactly the same pipeline, so every difference is paired: the same items, prompt, decoding and scorer.

| Item | Value |
| --- | --- |
| MathVista | `AI4Math/MathVista`, testmini, all 1,000 items (540 multiple choice, 460 free-form numeric) |
| MathVision | `MathLLMs/MathVision`, test, 300 items sampled with seed 42 from 3,040 (competition math, 16 subjects) |
| MMMU | `MMMU/MMMU`, validation, 500 items with an image, sampled with seed 42 across all 30 subjects |
| Prompt | The image followed by the question text (with lettered options for multiple choice). No answer-format instruction |
| Decoding | Greedy, up to 1,024 new tokens, one item at a time |
| Images | The same 1 MP cap as in training; MMMU questions with several images use the first image |

**Scoring is rule-based** (`common/scoring_logic.py`, no LLM judge):

- If the response has a `<CONCLUSION>` block, only that block is scored; otherwise the whole response is.
- Multiple choice: the answer letter is taken from the last explicit statement (for example "the answer is (C)", `\boxed{C}`, `**C**`, or an option's text written out in full).
- Numeric answers: the value in `\boxed{}` or the last number. Integers must match exactly; MathVista floats are compared after rounding to the precision the benchmark specifies; other floats within 1%.
- MathVision items whose answer is a letter are scored as multiple choice; open MMMU questions are scored numerically.

**Statistics.** Accuracy with a Wilson 95% CI; for each model pair, a paired bootstrap 95% CI of the difference (10,000 resamples of items) and an exact two-sided McNemar test on the items where exactly one model is right (`compare_runs.py`).

## 3. Results

### Accuracy

| Benchmark | Instruct | 95% CI | After SFT | 95% CI |
| --- | ---: | --- | ---: | --- |
| MathVista | 61.8% (618/1000) | [58.7, 64.8] | 61.8% (618/1000) | [58.7, 64.8] |
| MathVision | 26.7% (80/300) | [22.0, 31.9] | 25.7% (77/300) | [21.1, 30.9] |
| MMMU | 51.2% (256/500) | [46.8, 55.6] | 50.0% (250/500) | [45.6, 54.4] |

The SFT model's own summary file reports 25.0% (75/300) on MathVision. Its result file was written before answer options were stored per item, which the scorer uses to match an answer written as option text. The paired comparison gives both models the same options, which changes two SFT items; 25.7% is the number comparable with the Instruct model.

### Paired comparison

| Benchmark | Δ (pts) | 95% CI | SFT right, Instruct wrong | Instruct right, SFT wrong | McNemar p |
| --- | ---: | --- | ---: | ---: | ---: |
| MathVista | 0.0 | [−2.9, +2.9] | 109 | 109 | 1.00 |
| MathVision | −1.0 | [−6.7, +5.0] | 38 | 41 | 0.82 |
| MMMU | −1.2 | [−5.8, +3.4] | 65 | 71 | 0.67 |

No difference is statistically significant, and on MathVista the interval is narrow enough to rule out gains or losses larger than about 3 points.

### Breakdown and response behaviour

| | Instruct | After SFT |
| --- | ---: | ---: |
| MathVista, multiple choice (540) | 70.0% | 66.7% |
| MathVista, free-form numeric (460) | 52.2% | 56.1% |
| Mean response length, MathVista (characters) | 624 | 989 |
| Mean response length, MathVision | 1,637 | 1,413 |
| Mean response length, MMMU | 1,249 | 1,272 |
| No answer could be extracted: MathVista | 5.6% | 5.2% |
| No answer could be extracted: MathVision | 8.0% | 4.0% |
| No answer could be extracted: MMMU | 5.6% | 2.4% |

- The MathVista split by question type points in opposite directions (Instruct +3 on multiple choice, SFT +4 on free-form), but each subgroup has a CI of about ±5 points, so neither difference is reliable.
- Per-subject results on MMMU and MathVision rest on 4–56 items each and swing widely in both directions (for example MMMU Chemistry −35, Physics +32 with about 20 items each). They are noise at this sample size and are not interpreted.
- **Part of the flipping is decoding noise, not model difference.** A later check (E4.2, Task 3) evaluated the SFT model on 100 MathVista items twice with identical weights: one item at a time, and in batches of 16. Rerunning one item at a time reproduces the outputs exactly, but batching alone changes 18% of the extracted answers (accuracy stays the same, 60% vs 60%), because the GPU's bf16 arithmetic depends on batch size and greedy decoding flips near-tied tokens. So a sizeable share of the 22–27% of items that flip between the Instruct and SFT models would flip under any tiny perturbation; the net accuracy difference, not the flip count, is the meaningful measure.
- The structured format makes answers easier to extract: the SFT model's no-answer rate is lower on MathVision and MMMU. If some of the Instruct model's unextracted answers were correct, its scores would rise slightly (at most about 1.5 points on MMMU), which would not change the conclusion.

## 4. Discussion

**Why SFT did not raise accuracy.** The most likely reasons, which the current data cannot separate:

1. **Strong starting point.** The Instruct model has already been instruction-tuned by Qwen on large amounts of multimodal data, very likely including math and chart reasoning. LLaVA-CoT was built to teach structured reasoning to a weaker model (the authors fine-tuned Llama-3.2-11B-Vision); its GPT-4o traces are not clearly better than what Qwen2.5-VL-7B already produces.
2. **Format is learned first.** The loss curve flattens after about 5% of training, consistent with the model mainly learning the four-tag structure.
3. **Light adaptation.** One epoch of LoRA on 50k examples changes a small part of the model. The high number of flipped answers with no net change suggests the adaptation reshuffles behaviour rather than adding capability.

**Comparison with published numbers.** Qwen reports MathVista 68.2, MathVision 25.1 and MMMU 58.6 for this model. Our absolute numbers are lower on MathVista and MMMU because the pipeline differs: no answer-format instruction in the prompt, rule-based instead of GPT-based answer extraction, a 1 MP image cap, and one image per MMMU question. These choices apply equally to every model in Stage 4, so comparisons within the stage are fair, but our absolute numbers should not be quoted next to published ones without this caveat.

## 5. Limitations

- **One training run, one seed.** Run-to-run variation of SFT itself is not measured.
- **Subsets.** MathVision (300 of 3,040) and MMMU (500 of ~900) are seeded subsets; their CIs are correspondingly wider (about ±5–6 points).
- **Prompting.** No answer-format instruction and greedy decoding only; results under other prompts or sampling may differ.
- **MMMU images.** Questions with several images use the first image only.
- **Possible overlap.** MathVista is assembled from existing datasets, some of which (for example GeoQA+, ChartQA, AI2D, ScienceQA) also contribute images to LLaVA-CoT. Overlap between SFT training images and test images has not been checked; given the null result it cannot explain a gain, but it matters for later experiments.
- **Multi-turn data.** Only the first exchange of multi-turn conversations was used for training.

## 6. Implications for Stage 4

- **E4.2 (GRPO, in preparation)** starts from the E4.1 adapter. The SFT model's reliable CONCLUSION block makes a rule-based reward workable, and it starts at the same accuracy as the Instruct model. The RL domain is held-out GeoQA+ geometry: 2,464 training prompts and a 400-item test set, none of which share a diagram with the SFT data; the labels passed a hand audit (0 errors in 49 checked items).
- **E4.3 (cold start vs RL only)** becomes a central comparison: because SFT gave no accuracy gain, the question is whether SFT before RL helps RL at all, compared with RL started directly from the Instruct model.
- **Statistical power.** The large share of flipped items (22–27%) means a 400-item test can reliably detect differences of about 6 points, not 3–4. This is now part of the pre-registered E4.2 plan (`docs/E4_2_PLAN.md`).

## 7. Engineering notes

Several pipeline issues were found and fixed before the final numbers above. All final numbers come from the corrected pipeline, applied identically to both models.

| Issue | Effect | Fix |
| --- | --- | --- |
| MMMU options are stored as a text string, so they never reached the prompt | MMMU 2% in the smoke test | Options parsed and shown as (A)–(D) |
| Answer letter taken from the first match in the response | Letters mentioned during reasoning were scored | Last explicit statement; uppercase letters only; CONCLUSION block preferred |
| KV cache left off after training | Evaluation 3–5× slower | Cache re-enabled for generation |
| 1% relative tolerance applied to integer answers | 151 accepted for 150 | Integers exact; MathVista precision respected |
| MathVision letter answers read as numbers | Multiple-choice items never scored correct | Letter answers scored as multiple choice |
| `\boxed{\text{D}}` and boxed values with units not parsed | Hurt the free-text (Instruct) model more | LaTeX wrappers removed; value read before its unit |
| All images decoded at load time; batch 2 out of GPU memory | Crashes (53 GB RAM; GPU OOM) | Images decoded on demand; batch 1 × 16 accumulation; resolution cap |

Effect of the scorer corrections on the reported numbers (same model outputs, re-scored):

| | MathVista | MathVision | MMMU |
| --- | --- | --- | --- |
| SFT, first scorer → final | 62.2 → 61.8 | 22.3 → 25.7 | 50.0 → 50.0 |
| Instruct, first scorer → final | 61.6 → 61.8 | 25.0 → 26.7 | 51.0 → 51.2 |

## 8. Reproduction

```bash
# Training + evaluation of the SFT model (about 21.5 h training, 11.5 h evaluation on an L4)
python E4_1_sft_baseline.py --set output_root=<drive>/outputs
# resume after a Colab disconnect
python E4_1_sft_baseline.py --run-dir <run_dir>

# Instruct model without adapter, same evaluation
python E4_1_sft_baseline.py --mode eval --base-only --set output_root=<drive>/outputs

# Re-score saved outputs and compare the two runs
python E4_1_sft_baseline.py --mode analyze --run-dir <run_dir>
python compare_runs.py --a <instruct_run_dir> --b <sft_run_dir>
```

Run directories (Google Drive, `MMRM/research_stage_04/outputs/e4_1/`):

- SFT: `e4_1_sft_baseline_20261127_191312` (`adapter_final/`, `eval_*.jsonl`, `summary.json`, `comparison_vs_base.json`)
- Instruct: `e4_1_base_eval_20261129_101147`
