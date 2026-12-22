# GPU results (branch `gpu-comparisons`)

Predictions were written before every run: [PREDICTION.md](PREDICTION.md). Raw lines: [results/](results/).
Summaries are produced by `python analyze.py results/<file>.jsonl`. "Paired" = same seed, same batches.

## 1. Laptop RTX 4050 (6 GB), 2026-12-22 — GPT-2 small shape, random weights, byte tokens

Random weights and byte tokens because the laptop must not hold model or dataset files; speed and memory do not
depend on the weights. Held-out losses here are meaningless. Shared GPU with other sessions under a lock.
torch 2.5.1+cu121, transformers 4.57.6, 3 seeds, 2 untimed + 8 timed steps.

### Update methods, 2 rows x 1024 tokens, no repeats ([raw](results/laptop-rtx4050-update.jsonl))

| method | time a step vs fused torch SGD (median of 3 paired seeds, text / code) | faster in | peak memory |
| --- | --- | --- | --- |
| DSC `direct` (CUDA port) | 0.962 / 0.953 | 5 of 6 | 3.72 GB |
| DSC `in-backward` | 0.980 / 0.980 | 5 of 6 | 3.72 GB |
| LOMO 0.1.1 | 0.987 / 0.979 | 5 of 6 | 3.72 GB |
| Optimi SGD, gradient release | 0.980 / 0.989 | 5 of 6 | 3.71 GB |
| DSC `auto` (chose in-backward) | 0.989 / 0.986 | 6 of 6 | 3.72 GB |
| torch AdamW fused, fp32 | 1.021 / 1.025 | | 4.67 GB |
| DSC AdamW (`foreach=False`) | 1.039 / 1.082 | | 4.68 GB |
| Optimi AdamW, gradient release | 1.014 / 1.055 | | 4.67 GB |
| torch AdamW fused, **bf16 autocast** | **0.552 / 0.560** | 6 of 6 | 4.41 GB |

- Direct saves 4-5 % of a step against fused SGD; nothing saves peak memory at this length (the peak is the
  vocabulary logits and activations, not the gradients). Prediction 2 (direct needs more memory) failed.
- Mixed precision is worth 1.8x and is refused by `direct` and `prefix`.

### Input methods, 4 rows x 512 tokens, update fixed to fused AdamW fp32 ([raw](results/laptop-rtx4050-input.jsonl))

| data | positions encoded | all rows | `torch.unique` | DSC grouped | DSC adaptive | plain shared prefix | DSC prefix tree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary text | 100 % | 1.000 | 1.006 | 1.019 | 1.013 | 1.018 | 0.991 |
| 27 % repeated rows | 70 % | 1.000 | 0.821 | 0.782 | 0.776 | 0.867 | 0.747 |
| shared prompt 384 of 512 | 44 % | 1.000 | 1.019 | 1.023 | 1.002 | **0.534** | **0.551** |
| shared prompt 448 of 512 | 34 % | 1.000 | 0.971 | 1.000 | 0.995 | **0.454** | **0.426** |
| file revisions (12 versions) | 88 % | 1.000 | 5.46* | 0.996 | 0.992 | 6.08* | 1.004 |

Time a step relative to all rows, median of 3 paired seeds; all methods match the all-rows training loss to
<= 3e-6. *Two of three seeds were 5x slower for the two methods whose tensor shapes change every step, with the
6 GB card near full (4.7 GB peak): most likely Windows spilling GPU memory to system RAM; to be checked on the T4.

### Peak memory of one step ([raw](results/laptop-rtx4050-memory.jsonl), `mem_gpt2.py`)

fp32, random weights, 3 steps, allocator capped at the card's 6 GB (`set_per_process_memory_fraction(1.0)`;
without the cap Windows silently spills into system RAM and nothing runs out of memory). Peak GB, OOM = does not fit.

| model, tokens | fused torch SGD | DSC in-backward | LOMO | Optimi SGD | DSC `direct` | fused AdamW | Optimi AdamW (release) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small 124M, 1 x 128 | 1.25 | 0.93 | 0.93 | 0.93 | **0.70** | 2.18 | 1.86 |
| medium 355M, 1 x 128 | 3.07 | 1.94 | 1.94 | 1.94 | **1.76** | 5.71 | 4.58 |
| large 774M, 1 x 128 | **OOM** | 3.90 | 3.91 | 3.90 | **3.71** | OOM | OOM |
| small, 2 x 1024 | 3.62 | 3.62 | 3.62 | 3.62 | 3.63 | 4.55 | 4.56 |
| small, 2 x 1024, checkpointing + chunked loss | 1.16 | 1.02 | 1.02 | 1.02 | refuses | 2.09 | 1.95 |
| medium, 2 x 1024, checkpointing + chunked loss | 2.94 | 2.15 | 2.15 | 2.15 | refuses | 5.59 | 4.80 |
| large, 2 x 1024, checkpointing + chunked loss | OOM | 4.11 | 4.11 | 4.11 | refuses | OOM | OOM |

- Releasing gradients during backward lets GPT-2 large train on a 6 GB card where fused torch SGD runs out of
  memory: 2.2x the parameters on the same card. LOMO and Optimi do the same; this is their published claim.
- DSC `direct` needs 5-25 % less than LOMO / Optimi at 1 x 128 (no dense gradient at all, including the tied
  50257 x d head/embedding matrix), but refuses checkpointing and chunked losses.
- Nothing helps at 2 x 1024 without checkpointing and a chunked loss: the vocabulary logits and activations make
  the peak before any gradient exists. The DSC AdamW path (`foreach=False`) saves nothing.
- Training-mode losses of all SGD paths agree to 4 decimals (same seed, same batches).

### `direct-stream` (new on this branch) vs LOMO, peak GB ([raw](results/laptop-rtx4050-memory-stream.jsonl))

Each matrix is updated as soon as backward has finished with it (W -= lr X^T dY), X is saved through autograd so
checkpointing frees and recomputes it, and a projection called several times (chunked loss) sums its earlier calls
into one weight-sized buffer. Exact against torch SGD in fp64 (tests/test_direct_stream.py). First version held
the head's dY of every loss chunk and was 0.14 GB worse than LOMO on small 2 x 1024; fixed and re-measured.

| model, tokens, setting | LOMO | DSC `direct-stream` | change |
| --- | --- | --- | --- |
| small, 1 x 128, checkpointing | 0.93 | 0.57 | -39 % |
| medium, 1 x 128, checkpointing | 1.94 | 1.45 | -25 % |
| large, 1 x 128, checkpointing | 3.73 | 3.10 | -17 % |
| large, 1 x 128, no checkpointing | 3.90 | 3.71 | -5 % |
| small, 2 x 1024, checkpointing + chunked loss | 1.02 | 1.02 | 0 % |
| medium, 2 x 1024, checkpointing + chunked loss | 2.15 | 2.06 | -4 % |
| large, 2 x 1024, checkpointing + chunked loss | 4.11 | 3.93 | -4 % |

Never worse than LOMO in these runs. The large saving at short length comes from never building any dense matrix
gradient (LOMO builds each one, and the tied 50257 x d one lives through the whole backward); at long length the
activations dominate and the gain is the head/embedding gradient only. Speed not yet measured (T4 job A).

### GRPO-shaped step: shared prompt x memory-light updates ([raw](results/laptop-rtx4050-grpo.jsonl))

One prompt of 2,048 tokens, 8 completions of 256 tokens, loss -(advantage x log-prob); Qwen2.5 shapes with random
weights, bfloat16, non-reentrant checkpointing, vocabulary scores in 128 MB chunks. `separate` = 8 sequences of
2,304 tokens; `shared` = `dsc_core.shared_prefix.group_logprobs` (4,096 positions). Predictions 44-48.

| Qwen2.5 shape, optimizer | separate | shared |
| --- | --- | --- |
| 0.5B, `torch` AdamW (fused) | OOM | 4.10 GB / 1.48 s |
| 0.5B, AdaLomo | OOM | 2.47 GB / 1.88 s |
| 0.5B, LOMO | OOM | 1.96 GB / 1.41 s |
| 0.5B, `direct-stream` SGD | OOM | **1.76 GB** / 1.74 s |
| 0.5B, streamed Adafactor | OOM | 1.79 GB / 2.39 s |
| 1.5B, `direct-stream` SGD | | **4.07 GB** / 4.23 s |
| 1.5B, streamed Adafactor | | 4.36 GB / 12.18 s |

- Prediction 44 missed: separate + `direct-stream` was expected at ~2.7 GB and ran out of memory. The estimate
  counted only the checkpointed layer inputs of 18,432 tokens, not the recomputed layer's attention and MLP
  activations at that token count.
- Prediction 45 held: the combination is the lowest row, 2.3x below AdamW with the same shared prompt.
- Streamed Adafactor cost 2.9x the SGD step at 1.5B (three passes, each rebuilding every gradient product).

### Streamed Adafactor builds each gradient once; 1.5B LOMO and AdaLomo (jobs J and K, predictions 49-52)

| Qwen2.5 shape, shared prompt | before | gradient built once (J) | ... and passes in row blocks (K, current) |
| --- | --- | --- | --- |
| 0.5B, streamed Adafactor | 1.79 GB / 2.39 s | 1.81 GB / 2.14 s | 1.79 GB / 2.18 s |
| 1.5B, streamed Adafactor | 4.36 GB / 12.18 s | 4.58 GB / 5.12 s | **4.40 GB / 4.76 s** |
| 1.5B, LOMO | | 4.63 GB / 22.09 s | |
| 1.5B, AdaLomo | | 5.51 GB / 4.93 s | |

- Prediction 49 held for time (5-6.5 s predicted; 4.76 s after K, 1.12x the SGD step) and missed for memory in J
  (+0.22 GB, predicted at most +0.1): the whole-matrix passes made two extra gradient-sized temporaries. K reads
  the kept gradient in row blocks: +0.04 GB.
- Prediction 50 missed slightly: 2.18 s against 1.8-2.1 s; memory held.
- Prediction 51 missed: LOMO 4.63 GB (predicted ~4.3), AdaLomo 5.51 GB (predicted ~4.6). LOMO's 22 s step is out
  of line with its 0.5B time and is probably the Windows driver spilling into system memory near the card limit;
  not investigated.

### GRPO training curves, real Qwen2.5-0.5B-Instruct (job H, Colab T4, predictions 53-57, [raw](results/t4-grpo-curve.jsonl))

Task "What is a * b?" for two-digit a, b, reward 1 for the exact product; 4 prompts x 8 samples per step, 500 steps,
fp32, greedy accuracy on 300 held-out problems (none of them seen in training) every 50 steps, one seed. All prompts
of a step go through one `batch_logprobs` call; sampling without the model's repetition penalty.

| Update | lr | Step 0 | 100 | 200 | 300 | 400 | 500 | Peak | Update time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `torch` AdamW (fused) | 1e-6 | 38 % | 51 % | 51 % | 55 % | 59 % | **58 %** | 9.42 GB | 0.23 s |
| **streamed Adafactor** | 1e-6 | 38 % | 44 % | 49 % | 50 % | 59 % | **60 %** | **4.56 GB** | 0.46 s |
| `torch` AdamW (fused) | 3e-6 | 38 % | 33 % | 24 % | 38 % | 39 % | 35 % | 9.42 GB | 0.17 s |
| streamed Adafactor | 3e-6 | 38 % | 34 % | 43 % | 43 % | 39 % | 41 % | 4.55 GB | 0.47 s |
| `direct-stream` SGD | 0.03, 0.1, 0.3 | 38 % | 0 % | 0 % | 0 % | 0 % | 0 % | 3.80 GB | (no update once all rewards are 0) |

One seed on 300 problems: about +-3 points of noise per value.

- 53 (start accuracy 10-40 %): **passes**, 38 %.
- 54 (AdamW 3e-6 gains >= 10 points): **fails**: 3e-6 is too large for both adaptive methods and goes nowhere; at
  1e-6 AdamW gains 20 points.
- 55 (Adafactor within 5 points of AdamW at 3e-6): **6 points apart, Adafactor ahead**; at the better lr 1e-6 they
  end 2 points apart (60 vs 58 %), within the noise. Streamed Adafactor learns as well as AdamW with half the memory.
- 56 (best SGD 5+ points below AdamW, a too-high lr shows as collapse): **the grid was wrong**: all three SGD lrs
  collapse to 0 % within 50 steps, so this says nothing about SGD at a usable lr. My error: I took the lrs from
  LOMO-style fine-tuning, which clips the gradient norm; this update does not. Rerun with 1e-4 .. 3e-3 (job H2,
  prediction 58).
- 57 (decision): the README recommends streamed Adafactor for RL fine-tuning; SGD stays the memory floor.

### bfloat16 weights without an fp32 copy ([raw](results/laptop-rtx4050-memory-bf16.jsonl))

`direct-stream` keeps bfloat16 weights and rounds every update stochastically (unbiased; own random generator,
one rounding per weight per step). Baselines on bfloat16 weights: LOMO (no compensation), Optimi SGD (Kahan
summation, one extra bf16 buffer), fused torch SGD (round to nearest). Checkpointing + chunked loss; peak GB / step s.

| GPT-2, tokens | `direct-stream` bf16 | LOMO bf16 | Optimi SGD bf16 | torch SGD bf16 | `direct-stream` fp32 |
| --- | --- | --- | --- | --- | --- |
| medium, 1 x 128 | **0.78** / 0.25 | 1.08 / 0.49 | 1.65 / 0.19 | 1.55 / 0.17 | 1.45 / 0.16 |
| large, 1 x 128 | **1.60** / 0.37 | 2.00 / 0.60 | 3.36 / 0.98 | 3.25 / 0.30 | 3.10 / 0.24 |
| medium, 2 x 1024 | 1.20 / 0.64 | 1.19 / 0.57 | 1.85 / 0.53 | 1.49 / 0.52 | 2.06 / 1.33 |
| large, 2 x 1024 | 2.12 / 1.24 | 2.12 / 1.13 | | 3.16 / 1.09 | 3.98 / 2.82 |

- Halves memory against fp32 at every size; 20-28 % below LOMO bf16 at 1 x 128, equal at 2 x 1024 (step 9-12 %
  slower there: the rounding passes).
- Memory alone does not settle it: LOMO bf16 and torch bf16 lose updates smaller than bf16 resolution. Quality is
  job F (real GPT-2, WikiText, 200 steps). On a tiny CPU model the stochastic rounding run stayed 0.003 from fp64
  SGD on a 0.71 loss drop; round-to-nearest bf16 drifted 0.028.
- An independent review found three ways `direct-stream` could fail (a weight also read outside its module gave a
  silently wrong update; a bias-free first layer on raw inputs was refused; a module whose output never reaches the
  loss raised a false error); fixed before the cloud runs, see the commit log.

### Adafactor without matrix gradients ([raw](results/laptop-rtx4050-memory-adafactor.jsonl))

`dsc_core.stream.Adafactor`: the transformers Adafactor update (no momentum; equal to 1e-11 in fp64 tests),
streamed so no matrix gradient is stored (the tied GPT-2 embedding needs one weight-sized buffer). Baselines:
transformers Adafactor (dense gradients) and AdaLomo (same statistics, fused in backward from each dense
gradient). Checkpointing + chunked loss; peak GB / step s. Predictions 40-43 were written before the run.

| GPT-2, tokens | stream Adafactor | AdaLomo | transformers Adafactor | stream SGD (ref.) |
| --- | --- | --- | --- | --- |
| medium 1 x 128, fp32 | **1.63** / 0.44 | 1.94 / 0.58 | 3.07 / 0.32 | 1.45 / 0.16 |
| large 1 x 128, fp32 | **3.34** / 0.95 | 3.74 / 1.44 | OOM | 3.10 / 0.25 |
| medium 1 x 128, bf16 | **0.91** / 0.50 | 1.28 / 0.59 | 2.13 / 0.29 | 0.78 / 0.23 |
| large 1 x 128, bf16 | **1.75** / 0.86 | 2.25 / 1.32 | 3.97 / 1.04 | 1.61 / 0.42 |
| large 2 x 1024, fp32 | 3.98 / 4.18 | 4.12 / 3.70 | OOM | 3.93 / 2.72 |
| large 2 x 1024, bf16 | **2.13** / 1.86 | 2.25 / 1.96 | 3.97 / 1.44 | 2.13 / 1.25 |

- Memory: 11-29 % below AdaLomo at 1 x 128, 3-6 % at 2 x 1024; the adaptive update costs 0.1-0.25 GB over
  stream SGD. Predictions 40-41 held (3.34 vs ~3.4 predicted; AdaLomo bf16 2.25 vs ~2.1).
- Time: faster than AdaLomo except fp32 at 2 x 1024 (+13 %). Prediction 42 (1.5-2x stream SGD) held for bf16
  (2.0-2.1x) but not fp32 short rows (3.8x): three passes over every weight-gradient product.

## 2. Colab Tesla T4 (16 GB) — real GPT-2 weights, WikiText-103, NumPy code, Flask revisions

### AdamW vs DSC Light, GPT-2 small fine-tuning on WikiText-103 ([raw](results/t4-optim-adamw-light.jsonl))

8 x 512 tokens, 150 steps, 3 seeds, held-out loss on 32 rows. Rule written before the run: the method's best lr
must beat AdamW's best lr on 3/3 seeds at equal steps AND at equal wall-clock.

| lr | AdamW | DSC Light, equal steps | DSC Light at AdamW's wall-clock (step ~130 of 150) |
| --- | --- | --- | --- |
| 1e-4 (best for both) | 3.1309 | 3.1286, -0.07 %, 3/3 seeds | +0.14..+0.30 %, worse on 3/3 |
| 3e-4 | 3.1807 | 3.1561, -0.77 %, 3/3 seeds | -0.48..-0.57 %, better on 3/3 |

Step time 1.215 s vs 1.318 s (+8.5 %); peak 7.8 vs 8.8 GB. **Fails the rule** (loses at equal time at the best
lr). Prediction 13 (-0.5..-2 %) was 10x too optimistic for fine-tuning a pretrained model for 150 steps; her
earlier -4..-17 % were from-scratch runs. It is clearly more tolerant of a large learning rate.

### DSC Light and Muon vs AdamW from scratch (job E, predictions 29-31, [raw](results/t4-scratch-light-muon.jsonl))

GPT-2 shape 6 x 512 from one random init, WikiText-103, 16 x 256 tokens, 600 steps, 50-step warm-up for every
optimizer, lrs 6e-4 / 1.5e-3 (Muon 0.01 / 0.02, AdamW 1.5e-3 on the rest). Best lr of each method against
AdamW's best lr, held-out loss. Equal time: the method's loss at AdamW's total time, read by linear
interpolation between evaluations every 50 steps (this slightly favours AdamW, since the curves are convex).
The job hit its 1.5 h limit: seed 2 has AdamW only, so 2 seeds for the comparison.

| Method | Step (T4) | Seed 0, equal steps | Seed 1, equal steps | Seed 0, equal time | Seed 1, equal time |
| --- | --- | --- | --- | --- | --- |
| AdamW | 0.434 s | 5.6035 | 5.6328 | | |
| DSC Light, refresh every 10 | 0.454 s (+35 s statistics) | -1.96 % | -2.22 % | -0.71 % | -1.10 % |
| DSC Light, refresh every 50 | 0.454 s (+7 s statistics) | +0.01 % | -2.29 % | +0.90 % | -1.48 % |
| Muon | 0.514 s | **-6.38 %** | **-6.94 %** | **-4.06 %** | **-5.05 %** |

- 29 (light10 beats AdamW by 2-6 % at equal steps, 3/3 seeds): **at the lower edge, 2 of 2 measured seeds** (-1.96,
  -2.22 %); seed 2 not run.
- 30 (light50 within 0.5 % of light10, <= 3 % extra time, wins at equal time by 1.5-5 %): **fails.** Seed 0 is 2 %
  worse than light10 and its time is +6 % over AdamW, not +3 %; at equal time -1.5 % at best.
- 31 (Muon beats both by a further 2-5 % at equal time): **passes** (-3.3..-4.0 % below light10 at equal time).

Verdict: from scratch DSC Light gives about 1 % at equal time over AdamW; Muon (published, Jordan et al. 2024)
gives 4-5 % on the same runs. DSC Light does not reach the bar, so this package does not lead with it.
