# DSC Core: key results in full

The [README](../README.md) shows the short version of these tables. Every number here comes from a raw file in
this repository; predictions were written before each run ([PREDICTION.md](../benchmarks/gpu/PREDICTION.md)) and
misses are kept. All tables, older results and every raw run: [benchmarks/gpu/RESULTS.md](../benchmarks/gpu/RESULTS.md).

Memory and time on the laptop use random weights of the stated shape (they do not depend on the values); the
training curves, conversation trees, the 3B fit and the quality checks use real weights. Memory is in GiB
(2^30 bytes). Laptop times (Windows, RTX 4050 Laptop, one run per row) are indicative: they rank methods on one
card, not across cards.

## GRPO step on a 6 GB laptop GPU

One prompt of 2,048 tokens, 8 completions of 256 tokens, Qwen2.5-0.5B shape, bfloat16, gradient checkpointing,
RTX 4050 Laptop (6 GiB). Peak memory in GiB and time per step, one optimizer step over all 8 sequences
([raw](../benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl), [raw, micro-batches](../benchmarks/gpu/results/laptop-rtx4050-grpo-microbatch.jsonl),
[predictions written before the runs](../benchmarks/gpu/PREDICTION.md)).

| Optimizer | Usual trainer: 8 micro-batches of 1 sequence, gradients accumulated | Shared prompt (DSC Core) |
| --- | --- | --- |
| `torch` AdamW (fused) | 5.23 GiB, 24.9 s | 4.10 GiB, 1.43 s |
| `torch` SGD (fused) | 3.38 GiB, 16.3-16.7 s (2 per micro-batch: 4.61 GiB, 16.5 s) | 2.24 GiB, 1.36-1.52 s |
| AdaLomo | cannot accumulate (updates inside backward) | 2.47 GiB, 1.88 s |
| LOMO | cannot accumulate (updates inside backward) | 1.96 GiB, 1.41 s |
| **`direct-stream` SGD** | - | **1.76 GiB**, 1.78 s |
| **guarded SGD** (`max_change`) | - | **1.76 GiB**, 2.55-2.73 s |
| **streamed Adafactor** | - | **1.79 GiB**, 2.51 s |

For RL training use streamed Adafactor (1.79 GiB) or guarded SGD (1.76 GiB): plain `direct-stream` SGD collapses
in GRPO (below). For the same SGD update the two parts split the gain this way: running the prompt once takes
the usual trainer from 3.38 to 2.24 GiB and from about 16.5 s to 1.4 s a step (TRL, verl and Unsloth also share
prompts); streaming the update without storing gradients takes it on to 1.76 GiB and costs 20-30 % step time
(1.8 s). Of the 11x time gap, 4.5x is the positions run (18,432 against 4,096); two sequences per micro-batch are no
faster than one and four do not fit, so the rest is not micro-batching, and its cause was not measured. Putting all
8 sequences into one batch runs out of the card's memory with every optimizer tested. Times are from one laptop and
indicative: a step time is the median of steps 2-4 (step 1 is warm-up); of the three sessions in the micro-batch raw
file the first ran slower for every method (Adafactor 6.35 s, guard 3.53 s) and is left out here, the ranges show
the two later sessions. The LOMO and AdaLomo rows come from an earlier session on the same card.

The Qwen2.5-1.5B shape (3.1 GB of weights) also trains on the same card with the shared prompt:

| Qwen2.5-1.5B, shared prompt | Peak memory | Step |
| --- | --- | --- |
| **`direct-stream` SGD** | **4.07 GiB** | 4.23 s |
| **streamed Adafactor** | 4.40 GiB | 4.76 s |
| LOMO | 4.63 GiB | 22.1 s (likely spilling near the card limit; not investigated) |
| AdaLomo | 5.51 GiB | 4.93 s |

Streamed Adafactor first took 12.2 s here: it rebuilt each layer's gradient for each of its three passes. It now
builds a gradient of up to 320 MiB once (every projection of a 7B-class model fits), for 0.04 GiB more memory.

## Does it still learn?

GRPO on real Qwen2.5-0.5B-Instruct, task "What is a * b?" for two-digit numbers, 4 prompts x 8 samples per step,
500 steps, greedy accuracy on 300 held-out problems, fp32, one seed per row
([raw T4](../benchmarks/gpu/results/t4-grpo-curve.jsonl), [raw laptop](../benchmarks/gpu/results/laptop-rtx4050-grpo-guard.jsonl)):

| Update | lr | Accuracy, start | After 500 steps | Peak memory | Card |
| --- | --- | --- | --- | --- | --- |
| `torch` AdamW (fused) | 1e-6 | 38 % | 58 % | 8.78 GiB | Colab T4 |
| **streamed Adafactor** | 1e-6 | 38 % | **60 %** | **4.24 GiB** | Colab T4 |
| plain `direct-stream` SGD | 1e-4 | 38 % | 0 % (51 % at step 250, then collapse) | 4.23 GiB | Colab T4 |
| streamed Adafactor (control) | 1e-6 | 38 % | 63 % | 3.80 GiB | RTX 4050 laptop |
| **guarded SGD**, `max_change=3e-5` | 1e-4 | 38 % | **59 %** (44-61 % from step 100 on) | 3.80-4.23 GiB | RTX 4050 laptop |

Streamed Adafactor is the default for RL fine-tuning: it learns like AdamW with half the memory. Plain SGD
collapses at every learning rate tried (1e-4 to 0.3). Guarded SGD does not collapse; it ended 4 points below
Adafactor in the same session, inside the noise, so it is shown to train, not to match Adafactor. How far to trust
these rows: one seed on 300 problems gives a 95 % interval of about +-5.5 points per value; every grid was two
learning rates (guarded SGD: two caps each), the best value sat at the grid's lower edge each time, and it was
chosen on the same 300 problems that are reported. Peak memory here is set by the sampled completions'
activations, so all updates peak alike; the update sets the peak only when activations are small (above).

## Qwen2.5-3B on a 16 GB card

On a 16 GB Colab T4, full fine-tuning of the real Qwen2.5-3B (4 x 1024 tokens, checkpointing) fits with
`direct-stream` bf16 (7.61 GiB) and streamed Adafactor bf16 (8.20 GiB); `transformers` Adafactor, AdamW and Optimi
run out of memory, LOMO needs 8.26 GiB and AdaLomo 9.36 GiB. Against the same update at 0.5B (bf16, same rows):
streamed Adafactor 2.32 GiB, AdaLomo (Adafactor-like, fused in backward) 2.47 GiB, `transformers` Adafactor
3.91 GiB ([table](../benchmarks/gpu/RESULTS.md)).

## Conversation trees

300 OASST1 conversations with branching replies (1,716 threads), real Qwen2.5-0.5B-Instruct, fp32, checkpointing,
one forward + backward per conversation, RTX 4050 laptop ([raw](../benchmarks/gpu/results/laptop-rtx4050-tree-oasst.jsonl)):

| Layout | Positions | Time | Peak above weights |
| --- | --- | --- | --- |
| all threads in one padded batch | 838,856 | 2,373 s | 3.35 GiB |
| one thread at a time | 540,673 | 1,335 s | 3.48 GiB |
| **prefix tree (every shared turn once)** | **352,502** | **931 s** | **2.86 GiB** |

The tree's loss equals the padded batch's to 9e-7 relative. Training thread by thread takes 1.43x as long.

## What is measured

| Claim | Setting | Device |
| --- | --- | --- |
| Same SGD update: one sequence per micro-batch 3.38 GiB, 16.5 s; shared prompt 2.24 GiB, 1.4 s; shared prompt + `direct-stream` 1.76 GiB, 1.8 s | GRPO step above | RTX 4050, 6 GB |
| `direct-stream` bf16: 1.60 GiB vs 2.00 GiB for LOMO bf16, 0.37 s vs 0.60 s per step | GPT-2 large, 1 x 128 tokens, checkpointing | RTX 4050 |
| Streamed Adafactor bf16: 1.75 GiB vs 2.25 GiB for AdaLomo, 3.97 GiB for `transformers` Adafactor | same | RTX 4050 |
| `direct-stream` and streamed Adafactor are the same updates as plain SGD / `transformers` Adafactor | max difference below 1e-11, fp64 | CPU tests |
| Guarded SGD equals a reference per-weight clipped SGD | fp64 | CPU tests |
| Shared prompt and prefix trees equal separate sequences, log-probs and gradients | fp64, Llama and Qwen2, with checkpointing | CPU tests |
| At 2 x 1024 tokens `direct-stream` saves no memory over LOMO (activations dominate) | GPT-2 large, checkpointing | RTX 4050 |
| Streamed Adafactor learns like AdamW: 38 -> 60 % vs 38 -> 58 %, 4.24 vs 8.78 GiB | GRPO, real Qwen2.5-0.5B-Instruct, 500 steps, one seed | Colab T4 |
| Guarded SGD does not collapse: 38 -> 59 % (Adafactor 63 %); plain SGD collapses to 0 % | same task | RTX 4050 / Colab T4 |
| Prefix tree: 0.70x the time of thread-by-thread training, 0.39x of one padded batch, least memory | 300 OASST1 conversations, real Qwen2.5-0.5B-Instruct | RTX 4050 |
| Qwen2.5-3B full fine-tuning in 7.61 GiB (`direct-stream` bf16) / 8.20 GiB (streamed Adafactor bf16) | 4 x 1024 tokens, checkpointing | Colab T4, 16 GB |
| bf16 with stochastic rounding: 0.6-1.1 % higher held-out loss than fp32 SGD (Kahan 0.5-0.8 %, round to nearest 2.4-3.2 %) | real GPT-2 small, 200 steps | Colab T4 |
| Byte model: rescoring after an edit reused 79.9 % of scores, 1.63 s vs 7.52 s | 16-byte-window model, 45 real edits | CPU |

Full tables, the older GPT-2 CPU and T4 results and every raw run: [benchmarks/gpu/RESULTS.md](../benchmarks/gpu/RESULTS.md),
[benchmarks/README.md](../benchmarks/README.md). Review of claims and prior art: [REVIEW-2026-12-22.md](REVIEW-2026-12-22.md).
