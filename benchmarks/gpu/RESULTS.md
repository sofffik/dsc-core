# GPU results (branch `gpu-comparisons`)

Predictions were written before every run: [PREDICTION.md](PREDICTION.md). Raw lines: [results/](results/).
Summaries are produced by `python analyze.py results/<file>.jsonl`. "Paired" = same seed, same batches.

Memory units (found 2026-12-23, kept as first written): the laptop tables of section 1 give GiB = 2^30 bytes,
labelled "GB" in the older ones; the Colab T4 tables (section 2 and jobs H/H2) give GB = 10^9 bytes. The README
uses GiB throughout. GiB = GB / 1.074.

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
2,304 tokens in one batch; `shared` = `dsc_core.shared_prefix.group_logprobs` (4,096 positions). Predictions 44-48.
A usual trainer would run the 8 sequences as micro-batches with gradient accumulation instead; that baseline fits
and is measured in job M below.

| Qwen2.5 shape, optimizer | 8 sequences in one batch | shared |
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

### GRPO curves for SGD at smaller learning rates (job H2, predictions 58-60, same [raw](results/t4-grpo-curve.jsonl))

| `direct-stream` SGD lr | Step 0 | 50 | 100 | 200 | 250 | 300 | 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-4 | 38 % | 52 % | 33 % | 51 % | 51 % | **0 %** | 0 % |
| 3e-4 | 38 % | 28 % | 14 % | 0 % | 0 % | 0 % | 0 % |
| 1e-3, 3e-3 | 38 % | 0-1 % | 0 % | 0 % | 0 % | 0 % | 0 % |

- 58 (at least one lr does not collapse): **fails**: every lr collapses; 1e-4 reaches AdamW's level (52 % at step 50,
  51 % at 250) and then falls to 0 % between steps 250 and 300.
- 59 (best SGD ends 5-15 points below AdamW): **fails**, it ends at 0 %.
- 60 (decision): plain SGD is not usable for GRPO without a guard against large steps. The guard has to work inside
  the stream: LOMO's global norm clipping needs a second backward; a per-layer norm limit is known when each
  layer's gradient is formed. Not built yet. Streamed Adafactor stays the default; it is RMS-normalised and its
  update clipping is exactly such a per-layer guard, which is why it did not collapse.

### GRPO with the per-layer step guard (job H3, predictions 61-65, [raw](results/laptop-rtx4050-grpo-guard.jsonl))

`SGD(max_change=c)`: the stream scales each weight's step down so that RMS(step) <= c * max(RMS(weight), 1e-3)
(LARC's clipping mode, applied per weight when its gradient is formed; no second backward). This is a different
update from plain SGD, not a faster copy of it. Same task and settings as H/H2, but run on the laptop RTX 4050
(Colab refused a T4), one seed, 300 held-out problems (95 % interval about +-5.5 points per value).

| Update | lr | c | Step 0 | 50 | 100 | 200 | 300 | 400 | 450 | 500 | Pieces clipped | Update time (laptop) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| guarded SGD | 1e-4 | 3e-5 | 38 % | 46 % | 50 % | 53 % | 59 % | 57 % | 61 % | **59 %** | 11-13 % | 0.43 s |
| guarded SGD | 1e-4 | 1e-4 | 38 % | 53 % | 55 % | 58 % | 55 % | 57 % | 59 % | 56 % | 2-3 % | 0.42 s |
| guarded SGD | 1e-3 | 3e-5 | 38 % | 42 % | 44 % | 49 % | 56 % | 54 % | 57 % | 51 % | 59-62 % | 0.36 s |
| guarded SGD | 1e-3 | 1e-4 | 38 % | **3 %** | 25 % | 31 % | 42 % | 40 % | 45 % | 40 % | 19-37 % | 0.27 s |
| streamed Adafactor (control) | 1e-6 | - | 38 % | 50 % | 44 % | 55 % | 50 % | 58 % | 55 % | **63 %** | - | 0.75 s |

Peak memory was 3.80-4.23 GiB for every run, Adafactor included (activations of the sampled completions set the
peak here, and they vary with completion length). Plain SGD at lr 1e-4 collapsed to 0 % after step 250 in H2.

- 61 (one guarded setting >= 40 % at every evaluation from step 100): **passes**: both lr 1e-4 settings and
  lr 1e-3 with c = 3e-5 never fall below 44 %.
- 62 (best guarded setting ends 3-12 points below Adafactor): **passes at the edge**: 59 vs 63 % at step 500
  (4 points, inside the noise); the means of the last three evaluations are 59 vs 59 %.
- 63 (lr 1e-3, c = 3e-5 clips > 90 %; lr 1e-4, c = 1e-4 clips < 20 %): **half fails**: the first clips about
  60 %, not > 90 %; the second clips 2-3 %, as predicted. lr 1e-3 with the looser c = 1e-4 drops to 3 % at step 50
  and recovers only to 40-45 %: the guard limits the damage of a too-large lr but does not remove it.
- 64 (guard adds <= 20 % to the update time, no memory): **not measured cleanly**: H2's plain-SGD times are from
  the T4, these from the laptop, whose update steps run about 1.6x slower (Adafactor 0.75 s here vs 0.46 s on
  the T4). Memory: no difference visible against Adafactor. Job M measures the guard's cost on one card.
- 65 (decision): guarded SGD trains GRPO without collapse on this task (one seed, two lrs; the best setting is at
  the grid's lower lr edge, and the lr was chosen on the same 300 problems that are reported). The README names
  it as its own update and keeps streamed Adafactor as the default; "as good as Adafactor" is not shown.

### The usual trainer with micro-batches, and the guard's cost (job M, predictions 71-75, [raw](results/laptop-rtx4050-grpo-microbatch.jsonl))

QA pointed out that "8 separate sequences run out of memory" put all 8 sequences in one batch, while real trainers
use micro-batches with gradient accumulation. Same GRPO shape as above (Qwen2.5-0.5B shape, bf16, checkpointing,
prompt 2,048 + 8 x 256); `separate_mb1` runs one sequence per micro-batch and one optimizer step after all 8.
Peak in GiB; step time is the median of 4 steps. The first session ran slower throughout (shared AdamW 2.12 s,
streamed Adafactor 6.35 s, against 1.42-1.48 s and 2.18-2.51 s in other sessions), so its times were repeated in
two more sessions with the methods in alternating order; all three sessions are in the raw file.

| Layout, update | Peak | Step, session 1 | Step, sessions 2-3 |
| --- | --- | --- | --- |
| micro-batch 1, `torch` AdamW | 5.23 GiB | 24.1 s | 24.9 s |
| micro-batch 1, `torch` SGD | 3.38 GiB | 16.2 s | 16.7 s |
| shared prompt, `torch` AdamW | 4.10 GiB | 2.12 s | 1.42, 1.43 s |
| shared prompt, `direct-stream` SGD | 1.76 GiB | 1.88 s | 1.80, 1.76, 1.78 s |
| shared prompt, guarded SGD (`max_change=3e-5`) | 1.76 GiB | 3.53 s | 2.73, 2.55 s |
| shared prompt, streamed Adafactor | 1.79 GiB | 6.35 s | 2.51 s |

- 71 (AdamW micro-batch 1 fits in 4.1-4.6 GB): **fits, but the range fails**: 5.23 GiB, 1.13 GiB above AdamW with
  the shared prompt. The shared prompt does not decide whether AdamW fits on this card, but it saves memory.
- 72 (SGD micro-batch 1 in 2.2-2.7 GB, 0.4-0.9 above `direct-stream`): **fails**: 3.38 GiB, 1.62 GiB above. Which
  part of one 2,304-token sequence sets the peak was not measured.
- 73 (micro-batch 1 is 3-5x slower): **fails, it is slower than predicted**: SGD 16.7 s vs `direct-stream` 1.78 s
  (9.4x), AdamW 24.9 s vs 1.43 s (17x), for 4.5x more positions. Eight small backward passes use the card worse
  than one pass over 4,096 positions; the split of the time was not measured.
- 74 (decision): done: the README compares with micro-batch 1 and drops the "out of memory" claim for the usual
  trainer; the one-batch result is kept as one sentence.
- 75 (guard: memory within 0.05 GB, step at most +20 %): **memory passes** (identical peaks), **time fails**: +45-52 %
  in sessions 2-3. The squared norm of each weight's step costs about as much as forming the step itself (a Gram
  product of the input and output gradients). A cheaper norm (for example a sketch) is the next thing to try if
  the guard is used for speed.

### Splitting the gain, and larger micro-batches (job M2, predictions 76-79, same [raw](results/laptop-rtx4050-grpo-microbatch.jsonl))

QA asked which part of the 3.38 -> 1.76 GiB gain comes from the shared prompt and which from streaming, and whether
the usual trainer's time gap is just micro-batch 1. One session, `torch` SGD bf16 unless named, step = median of
steps 2-4; the shared rows ran twice (before and after the micro-batch rows).

| Layout | Peak | Step |
| --- | --- | --- |
| 1 sequence per micro-batch | 3.38 GiB | 16.32 s |
| 2 sequences per micro-batch | 4.61 GiB | 16.52 s |
| 4 sequences per micro-batch | out of memory | - |
| shared prompt, gradients stored | 2.24 GiB | 1.52, 1.36 s |
| shared prompt, `direct-stream` (no stored gradients) | 1.76 GiB | 1.79, 1.82 s |

- 76 (`torch` SGD with the shared prompt at 2.1-2.4 GiB): **passes**, 2.24 GiB. The gain splits into 1.14 GiB from
  running the prompt once and 0.48 GiB from streaming. Streaming costs 20-30 % step time against `torch` SGD here.
- 77 (micro-batch 2: +0.3-0.7 GiB, 0.55-0.75x the time): **fails**: +1.23 GiB and no faster (16.52 vs 16.32 s).
- 78 (micro-batch 4: +1.0-2.0 GiB or out of memory, 0.4-0.6x the time): out of memory, so the time part is untested.
  The time gap of about 11x (16.3 s vs 1.4-1.5 s for the same `torch` SGD) is 4.5x from positions; the rest is not
  the micro-batch size, and where it comes from (attention path for 2,304-token sequences, per-pass overhead) was
  not measured.
- 79 (decision): done: the README states both parts of the memory gain and the time split.

### Conversation trees, prefix tree vs separate threads (job T, predictions 66-70, [raw](results/laptop-rtx4050-tree-oasst.jsonl))

300 English OASST1 conversations with more than one thread (1,716 threads, 550,265 tokens with the Qwen tokenizer;
3 more conversations as warm-up; apache-2.0), threads cut at 1,024 tokens, none over 4,096 tree nodes. Real
Qwen2.5-0.5B-Instruct, fp32, gradient checkpointing, one forward + backward per conversation, laptop RTX 4050.
`padded` = all threads of a conversation in one padded batch; `each` = one thread at a time, gradients
accumulated; `tree` = `dsc_core` prefix tree, every shared turn once (dense node mask). Peak = memory above the
weights, gradients included (fp32 gradients alone are 1.84 GiB).

| Layout | Positions run | Time, 300 conversations | Peak extra memory | Out of memory |
| --- | --- | --- | --- | --- |
| padded batch | 838,856 (1.55x) | 2,373 s (2.55x) | 3.35 GiB | 0 |
| one thread at a time | 540,673 (1.00x) | 1,335 s (1.43x) | 3.48 GiB | 0 |
| **prefix tree** | **352,502 (0.65x)** | **931 s (1.00x)** | **2.86 GiB** | 0 |

Tree loss equals padded loss to 9.0e-7 relative on every conversation (fp32).

- 66 (tree / each positions 0.60-0.70; padded / each 1.3-2.0): **passes**, 0.65 and 1.55.
- 67 (tree time 0.60-0.80 x each and 0.35-0.60 x padded): **passes**, 0.70 and 0.39. Time follows positions.
- 68 (each lowest memory; tree within 1.5x of each; padded >= 1.2x tree): **fails in the good direction**: the
  tree is lowest (2.86 GiB), `each` highest (3.48 GiB), padded only 1.17x the tree. Why `each` peaks above the tree was not measured
  (the peak is a maximum over 300 conversations and may come from one allocator state); the claim kept is only
  that the tree needs no more memory than the other two layouts here.
- 69 (tree loss = padded loss to <= 1e-5): **passes**, 9.0e-7.
- 70 (decision): conversation trees become a measured use case in the README: 1.43x faster than training thread
  by thread on OASST1-style data and 2.55x faster than one padded batch, with the same loss and less memory.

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

### Full fine-tuning of real open models on a 16 GB card (job G, predictions 36-39, [raw](results/t4-cloud-mem.jsonl))

Qwen2.5 base models, 4 x 1024 tokens, gradient checkpointing, chunked loss, one step after warm-up; peak GB, OOM =
out of memory. T4 has no bfloat16 tensor cores, so bf16 step times are not representative; memory is.

| Update | 0.5B | 1.5B | 3B |
| --- | --- | --- | --- |
| `torch` SGD fp32 | 4.60 | 13.43 | OOM |
| `torch` AdamW fp32 | 8.55 | OOM | OOM |
| `torch` SGD bf16 | 3.04 | 7.17 | 13.75 |
| `torch` AdamW bf16 | 5.03 | 13.34 | OOM |
| Optimi SGD bf16 (Kahan) | 3.48 | 8.03 | OOM |
| Optimi AdamW bf16 (Kahan) | 5.47 | OOM | OOM |
| HF Adafactor bf16 | 4.19 | 9.95 | OOM |
| LOMO bf16 | 2.49 | 4.97 | 8.86 |
| AdaLomo bf16 | 2.65 | 5.91 | 10.05 |
| `direct-stream` SGD fp32 | 3.36 | 8.34 | OOM |
| **`direct-stream` SGD bf16** | **2.22** | **4.41** | **8.17** |
| **streamed Adafactor bf16** | 2.49 | 4.88 | 8.80 |

- 36 (fp32 torch SGD fits 0.5B and 1.5B, not 3B; fp32 AdamW only 0.5B): **passes**.
- 37 (bf16 AdamW fits 1.5B, not 3B; Optimi AdamW bf16 fits 1.5B): torch part **passes**; Optimi AdamW bf16 at 1.5B
  **fails** (OOM; its Kahan buffers add a weight-sized copy).
- 38 (`direct-stream` bf16 fits 3B at 7-8 GB, 0.1-0.5 GB below LOMO bf16; fp32 fits 3B at 13-14 GB): bf16 **passes**
  at 8.17 GB, 0.69 GB below LOMO; fp32 at 3B **fails** (OOM).
- Not predicted: streamed Adafactor bf16 trains the 3B model in 8.80 GB, where HF Adafactor does not fit and AdaLomo
  needs 10.05 GB.

### bfloat16 weights: quality of the rounding (job F, prediction 35, [raw](results/t4-bf16-quality.jsonl))

Real GPT-2 small, WikiText-103, 4 x 512 tokens, 200 SGD steps, held-out loss, mean of 2 seeds; gap to fp32 SGD.

| Update | lr 1e-3 | gap | lr 1e-4 | gap | Peak |
| --- | --- | --- | --- | --- | --- |
| `torch` SGD fp32 | 3.3886 | | 3.4533 | | 3.94 GB |
| `direct-stream` fp32 | 3.3886 | 0 (identical) | 3.4533 | 0 (identical) | 3.95 GB |
| `direct-stream` bf16, stochastic rounding | 3.4253 | +1.08 % | 3.4755 | +0.64 % | 3.31 GB |
| Optimi SGD bf16, Kahan summation | 3.4143 | +0.76 % | 3.4717 | +0.53 % | 3.57 GB |
| LOMO bf16 | 3.4700 | +2.40 % | 3.5627 | +3.17 % | 3.31 GB |
| `torch` SGD bf16 (round to nearest) | 3.4700 | +2.40 % | 3.5627 | +3.17 % | 3.31 GB |

- 35 (stochastic rounding within 0.5 % of fp32; LOMO / nearest clearly worse at 1e-4, close at 1e-3): **fails on the
  bound**: stochastic rounding is 0.6-1.1 % behind fp32 and 0.1-0.3 % behind Kahan summation, which costs 0.26 GB
  more. Round to nearest (LOMO bf16 gives the same numbers) is 2.4-3.2 % behind at both rates, so "close at 1e-3" also
  fails. Choice: bf16 with stochastic rounding is a memory/quality trade-off, not free; for quality use Kahan.

### Muon and SOAP fine-tuning pretrained GPT-2 small (job D, predictions 14-15, [raw](results/t4-finetune-muon-soap.jsonl))

Same setting as the AdamW vs DSC Light table above (8 x 512 tokens, 150 steps, 3 seeds); AdamW numbers from that
job (same card type and code, a different session). Best lr of each method, held-out loss.

| Seed | AdamW 1e-4 | Muon 1e-3 | SOAP 3e-4 |
| --- | --- | --- | --- |
| 0 | 3.1393 | 3.1414 (+0.07 %) | 3.1395 (+0.01 %) |
| 1 | 3.1309 | 3.1333 (+0.08 %) | 3.1285 (-0.08 %) |
| 2 | 3.1235 | 3.1262 (+0.09 %) | 3.1194 (-0.13 %) |
| Step | 1.215 s | 1.61 s | 1.80 s (+44 s of basis updates) |

- 14 (Muon within 1 % of AdamW): **passes**, 0.1 % behind on 3/3 seeds.
- 15 (SOAP -0.5..-2 % at equal steps, loses at equal time): equal steps **fails** (0 to -0.13 %); loses at equal time
  **passes** (+48 % a step). Fine-tuning a pretrained model for 150 steps leaves no room for any of these optimizers.

### Long shared beginnings in real open data (job D, predictions 17-20, [raw](results/prefix-scan.jsonl))

2,000 groups per dataset (491 trajectories for the agent set), GPT-2 tokens; repeated = share of tokens a prefix
tree would not recompute.

| Dataset | 2k cap | 4k cap | 8k cap | Prediction |
| --- | --- | --- | --- | --- |
| OASST1 conversation trees (more than one thread) | 34.8 % | 34.6 % | 34.6 % | 17: 40-60 %, **lower** |
| UltraFeedback, 4 completions a prompt | 18.7 % | 18.6 % | 18.6 % | 18: 15-30 %, **passes** |
| SWE-Gym OpenHands trajectories, one sample per call | 94.9 % | 94.6 % | 94.3 % | 19: 80-95 %, **passes** |

In the agent set every call extends the previous one (9,139 of 9,139), so one sequence per trajectory with a loss
mask removes almost all repeats without a tree (19 passes). nebius/SWE-agent-trajectories gave no groups (format not
read; not counted). Decision 20: OASST1 trees (35 %, nothing simpler removes it) are worth a GPU comparison of
`prefix` against separate threads; UltraFeedback (19 %) and linear agent logs are not.

### Update methods on real GPT-2 small (job A, predictions 1-6, [raw](results/t4-update.jsonl))

4 x 1024 tokens, no checkpointing, 14 steps, 3 seeds, lr 5e-5; median step, peak, held-out loss (mean).

| Update | Text step | Text peak | Text loss | Code step | Code loss |
| --- | --- | --- | --- | --- | --- |
| `torch` SGD (fused) | 1.33 s | 7.47 GB | 3.2974 | 1.38 s | 1.6130 |
| `dsc_direct` / `dsc_inbackward` / `direct-stream` | 1.35-1.38 s | 7.47-7.48 GB | 3.2975 | 1.36-1.38 s | 1.6131 |
| LOMO / Optimi SGD | 1.36-1.38 s | 7.47 GB | 3.2974 | 1.36-1.37 s | 1.6130 |
| `torch` AdamW (fused) | 1.38 s | 8.49 GB | 3.1456 | 1.38 s | 1.4237 |
| `dsc_adamw` | 1.40 s | 8.49 GB | 3.1456 | 1.40 s | 1.4237 |
| `torch` AdamW, fp16 autocast | **0.46 s** | 7.58 GB | 3.1574 | **0.46 s** | 1.4514 |
| HF Adafactor | 1.42 s | 7.47 GB | 3.1409 | 1.42 s | 1.4650 |
| **streamed Adafactor** | 1.41 s | 7.48 GB | 3.1409 (same) | 1.40 s | 1.4650 (same) |
| AdaLomo | 1.45 s | 7.47 GB | 3.2320 | 1.44 s | 1.4991 |

- 1 (`dsc_direct` within 5 % of torch SGD in time): **passes**.
- 2, 3 (direct higher peak than in-backward; in-backward / LOMO / Optimi one gradient copy below torch SGD): **fail**:
  without checkpointing the activations and the logits set the peak, and all SGD variants peak within 0.01 GB.
- 4 (fp16 autocast at least 2x faster): **passes**, 3.0x.
- 5 (`dsc_adamw` 3-10 % slower than fused AdamW): **better than predicted**, +1.5 %.
- 6 (all SGD methods equal, worse than AdamW): **passes**.
- Streamed Adafactor gives HF Adafactor's held-out loss to 4 decimals on both data sets, at the same peak here and 1 %
  faster.

### Input methods on real GPT-2 small (job B, predictions 7-12, [raw](results/t4-input.jsonl))

8 x 512 tokens, update fused AdamW fp32, 14 steps, 3 seeds; median step and positions encoded a step (of 4,096).

| Data | all rows | row grouping (`torch_unique` / `dsc_grouped`) | `plain_prefix` | `dsc_prefix` |
| --- | --- | --- | --- | --- |
| text, no repeats | 1.23 s | 1.24 / 1.26 s (+1-3 %) | 1.30 s (+5 %) | 1.33 s (+8 %) |
| Flask revisions | 1.34 s | 1.10 / 1.08 s, 3,145 positions (-23 %) | 1.11 s | 1.09 s |
| 27 % repeated rows | 1.32 s | 1.11 / 1.08 s, 3,072 positions (-25 %) | 1.10 s | 1.08 s |
| 384 shared + 128 own tokens | 1.32 s | 1.32 s (nothing to group) | **0.47 s**, 1,408 positions, 4.13 GB | 1.32 s (falls back) |
| 448 shared + 64 own tokens | 1.32 s | 1.32 s | **0.34 s**, 960 positions, 3.39 GB | 0.79 s, 960 positions |

Held-out losses are identical for every method on every data set (12 passes at that level; per-step training losses
not compared here).
- 7 (text: no saving, checks cost <= 2 %): **fails**: the prefix checks cost 5-8 %; grouping 1-3 %.
- 8 (revisions: 25-60 % fewer positions, slightly less time saved): 23 % fewer positions, 19 % less time, **just below**.
- 9 (dups27: ~25 % fewer positions, ~20 % less time; torch_unique and dsc_grouped within 3 %; dsc_grouped higher peak):
  first three **pass** (25 %, 18 %, 2.3 %); peak **fails** (equal, 8.39 GB).
- 10 (prompt384: plain prefix 1,408 positions, >= 45 % less time; dsc_prefix falls back): **passes** (-64 %).
- 11 (prompt448: dsc_prefix not faster than plain prefix): **passes**, plain prefix is 2.3x faster (flash kernel vs a
  dense 960 x 960 mask).

