# DSC Core

**Full fine-tuning and RL for any Hugging Face language model in little GPU memory, with exact updates.**

[![Tests](https://github.com/sofffik/dsc-core/actions/workflows/tests.yml/badge.svg)](https://github.com/sofffik/dsc-core/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

DSC (Dynamic Structural Compression) avoids work that repeats. For training this means three things that combine:

- **Shared prompt, run once.** In GRPO/PPO a prompt has 8-64 sampled completions. DSC Core runs the prompt once
  and lets every completion attend to it, with the log-probabilities and gradients of separate sequences.
  Works for any `transformers` decoder (Qwen, Llama, Mistral, GPT-2, ...), also with prefix trees.
- **No weight gradients stored.** `direct-stream` updates every weight matrix inside the backward pass from its
  input and output gradient (exact SGD), so no gradient tensor is ever built, also with gradient checkpointing.
- **Adaptive update in SGD memory.** A streamed Adafactor gives the `transformers` Adafactor update (no momentum)
  without storing gradients; bfloat16 weights need no fp32 copy (unbiased stochastic rounding).

## Result: GRPO step on a 6 GB laptop GPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/grpo-memory-dark.svg">
  <img src="docs/grpo-memory-light.svg" width="880" alt="Peak GPU memory of one GRPO step on a 6 GB GPU: the usual trainer runs out of memory with every optimizer; with the DSC Core shared prompt, direct-stream SGD needs 1.76 GB, 2.3x less than AdamW">
</picture>

One prompt of 2,048 tokens, 8 completions of 256 tokens, Qwen2.5-0.5B shape, bfloat16, gradient checkpointing,
RTX 4050 Laptop (6 GB). Peak memory and time per step ([raw data](benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl),
[predictions written before the run](benchmarks/gpu/PREDICTION.md)).

| Optimizer | 8 separate sequences (usual trainer) | Shared prompt (DSC Core) |
| --- | --- | --- |
| `torch` AdamW (fused) | out of memory | 4.10 GB, 1.48 s |
| AdaLomo | out of memory | 2.47 GB, 1.88 s |
| LOMO | out of memory | 1.96 GB, 1.41 s |
| **`direct-stream` SGD** | out of memory | **1.76 GB**, 1.74 s |
| **streamed Adafactor** | out of memory | **1.79 GB**, 2.18 s |

The Qwen2.5-1.5B shape (3.1 GB of weights) also trains on the same card with the shared prompt:

| Qwen2.5-1.5B, shared prompt | Peak memory | Step |
| --- | --- | --- |
| **`direct-stream` SGD** | **4.07 GB** | 4.23 s |
| **streamed Adafactor** | 4.40 GB | 4.76 s |
| LOMO | 4.63 GB | 22.1 s (likely spilling near the card limit; not investigated) |
| AdaLomo | 5.51 GB | 4.93 s |

Streamed Adafactor first took 12.2 s here: it rebuilt each layer's gradient for each of its three passes. It now
builds a gradient of up to 320 MiB once (every projection of a 7B-class model fits), for 0.04 GB more memory.

### Does it still learn?

GRPO on real Qwen2.5-0.5B-Instruct, task "What is a * b?" for two-digit numbers, 4 prompts x 8 samples per step,
500 steps, greedy accuracy on 300 held-out problems, Colab T4, fp32, one seed (about +-3 points of noise)
([raw](benchmarks/gpu/results/t4-grpo-curve.jsonl)):

| Update, lr 1e-6 | Accuracy, start | After 500 steps | Peak memory |
| --- | --- | --- | --- |
| `torch` AdamW (fused) | 38 % | 58 % | 9.42 GB |
| **streamed Adafactor** | 38 % | **60 %** | **4.56 GB** |

Streamed Adafactor is the recommended update for RL fine-tuning. Plain `direct-stream` SGD is not: at lr 1e-4 it
reached the same 51-52 % but collapsed to 0 % after step 250, and larger rates collapsed at once. It has no guard
against a large step yet; Adafactor's per-layer update clipping is one, which is why it stays stable.

On a 16 GB Colab T4, full fine-tuning of the real Qwen2.5-3B (4 x 1024 tokens, checkpointing) fits with
`direct-stream` bf16 (8.17 GB) and streamed Adafactor bf16 (8.80 GB); `transformers` Adafactor, AdamW and Optimi
run out of memory, LOMO needs 8.86 GB and AdaLomo 10.05 GB ([table](benchmarks/gpu/RESULTS.md)).

## Install

Python 3.10 or later:

```sh
pip install "dsc-core[hf] @ git+https://github.com/sofffik/dsc-core"
```

From a checkout: `pip install .` (NumPy only), `pip install ".[torch]"` or `pip install ".[hf]"`.

## Example: one GRPO-style update

What one step of the code below does, stage by stage:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/grpo-example-dark.svg">
  <img src="docs/grpo-example-light.svg" width="880" alt="One GRPO step, stage by stage: rollout of 8 completions, forward, backward and peak memory. The usual trainer copies the prompt 8 times, keeps every gradient until one optimizer step and runs out of a 6 GB card with every optimizer tested; DSC Core runs the prompt once and updates each layer the moment its gradient exists, peaking at 1.76 GB; with the same shared prompt AdamW needs 4.10 GB, AdaLomo 2.47 GB, LOMO 1.96 GB">
</picture>

A tiny random Qwen2, no download ([examples/grpo_quickstart.py](examples/grpo_quickstart.py)); replace the model
with `AutoModelForCausalLM.from_pretrained(...)` for a real one.

```python
from dsc_core.shared_prefix import batch_logprobs
from dsc_core.stream import Adafactor, stream_step

model.gradient_checkpointing_enable(dict(use_reentrant=False))
optimizer = Adafactor()                                  # omit for exact plain SGD
with stream_step(model, lr=1e-6, optimizer=optimizer) as step:
    for groups, advantages in batches:                   # groups: [(prompt (P,), completions (K, C)), ...]
        logps = batch_logprobs(model, groups)            # one pass; each (K, C) as K separate sequences
        loss = -sum((a[:, None] * lp).mean() for a, lp in zip(advantages, logps)) / len(groups)
        step(loss)                                       # backward + streamed update
```

Put all prompts of a step into one `batch_logprobs` call (`group_logprobs` is the one-prompt form): a layer
called several times in one step makes `direct-stream` keep a weight-sized buffer for it.

Other entry points: `causal_loss_stats(model, tokens, "prefix" | "grouped" | "adaptive")` for ordinary batches
whose rows repeat or share prefixes (any decoder), and `sgd_step(model, lr, "direct-stream" | "in-backward")`.

## What is measured

All numbers come from runs in this repository; predictions were written before each run, and misses are kept.
Memory and time on the laptop use random weights of the stated shape (they do not depend on the values); the
training curves, the 3B fit and the quality checks use real weights on a Colab T4.

| Claim | Setting | Device |
| --- | --- | --- |
| Shared prompt + `direct-stream`: 1.76 GB where 8 separate sequences run out of memory with every optimizer | GRPO step above | RTX 4050, 6 GB |
| `direct-stream` bf16: 1.60 GB vs 2.00 GB for LOMO bf16, 0.37 s vs 0.60 s per step | GPT-2 large, 1 x 128 tokens, checkpointing | RTX 4050 |
| Streamed Adafactor bf16: 1.75 GB vs 2.25 GB for AdaLomo, 3.97 GB for `transformers` Adafactor | same | RTX 4050 |
| `direct-stream` and streamed Adafactor equal plain SGD / `transformers` Adafactor | max difference below 1e-11, fp64 | CPU tests |
| Shared prompt and prefix trees equal separate sequences, log-probs and gradients | fp64, Llama and Qwen2, with checkpointing | CPU tests |
| At 2 x 1024 tokens `direct-stream` saves no memory over LOMO (activations dominate) | GPT-2 large, checkpointing | RTX 4050 |
| Streamed Adafactor learns like AdamW: 38 -> 60 % vs 38 -> 58 %, 4.56 vs 9.42 GB | GRPO, real Qwen2.5-0.5B-Instruct, 500 steps | Colab T4 |
| Qwen2.5-3B full fine-tuning in 8.17 GB (`direct-stream` bf16) / 8.80 GB (streamed Adafactor bf16) | 4 x 1024 tokens, checkpointing | Colab T4, 16 GB |
| bf16 with stochastic rounding: 0.6-1.1 % higher held-out loss than fp32 SGD (Kahan 0.5-0.8 %, round to nearest 2.4-3.2 %) | real GPT-2 small, 200 steps | Colab T4 |
| Byte model: rescoring after an edit reused 79.9 % of scores, 1.63 s vs 7.52 s | 16-byte-window model, 45 real edits | CPU |

Full tables, the older GPT-2 CPU and T4 results and every raw run: [benchmarks/gpu/RESULTS.md](benchmarks/gpu/RESULTS.md),
[benchmarks/README.md](benchmarks/README.md). Review of claims and prior art: [docs/REVIEW-2026-12-22.md](docs/REVIEW-2026-12-22.md).

## Limits

- Training curves: one task, one model size, one seed each (about +-3 points of noise). Plain `direct-stream` SGD
  collapses in GRPO without a step guard; use streamed Adafactor there.
- bfloat16 weights with stochastic rounding trade 0.6-1.1 % held-out loss for memory (Kahan summation is 0.1-0.3 %
  better and needs one more weight-sized bf16 buffer).
- `direct-stream` streams `nn.Linear`, `nn.Embedding` and GPT-2 `Conv1D` weights; any other parameter is updated
  in the backward pass from its gradient. A weight read outside its module raises an error instead of training
  wrongly. Reentrant checkpointing and autocast are refused (use bfloat16 weights).
- Streamed Adafactor has no momentum; a tied input/output embedding needs one weight-sized buffer, and one
  layer gradient of up to 320 MiB exists at a time (`Adafactor(cache_bytes=0)` removes it at a 3x compute cost).
- Shared prompts need right-padded completions (mask padded log-probs in the loss) and no sliding-window layers.
  Prefix trees use a dense node mask and are meant for batches up to a few thousand tokens.
- Repeated-input methods only help when inputs repeat. On ordinary text they cost a little.

## Prior art

Each part has close relatives; what this package adds is that they run together, exactly, on any decoder.

- Shared prompts in RL training: TRL AsyncGRPO tree packing, Unsloth, verl and [Prefix Grouper](https://arxiv.org/abs/2506.05433)
  already ship it; Tree Training (arXiv 2511.00413) and PrefixFlow (arXiv 2606.01143) report larger speedups.
- Updates in the backward pass: [LOMO / AdaLomo](https://github.com/OpenLMLab/LOMO), [Optimi](https://github.com/warner-benjamin/optimi),
  the [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html);
  they form each layer's dense gradient, which `direct-stream` does not. Torch7's `accUpdateGradParameters`
  applied the same direct update; GRASS (arXiv 2406.17660) and FORGE (arXiv 2606.22932) also avoid dense gradients.
- An exact Adafactor update applied from layer factors without the dense gradient was not found published
  (search of 2026-12-22; absence is not proof).

## More

[Training guide](docs/TRAINING.md) · [PyTorch and CUDA](docs/PYTORCH.md) · [GPT-2 notes](docs/GPT2.md) ·
[Byte-model applications](docs/APPLICATIONS.md) · [VS Code](examples/vscode/README.md) · [GitHub Actions](examples/GITHUB.md)

Tests: `python -m unittest discover -s tests` (CPU; the CUDA tests run when a GPU is present).

## Origin and license

Adapted from Sofia Budman's [MLCodec DSC research](https://github.com/sofffik/mlcodec/tree/3224b0b5be27c4b7014838432a7b7e7d6deb6322).
The package also contains the original small NumPy byte model that rescores only the text an edit changed.

Copyright © 2026 Sofia Budman. Licensed under the [Apache License 2.0](LICENSE). Releases up to 0.9.0 were published
under the PolyForm Noncommercial License 1.0.0.
