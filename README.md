# DSC Core

**DSC Core is a PyTorch library for full fine-tuning and GRPO-style RL of Hugging Face decoder models in little GPU
memory: it runs a shared prompt once for all sampled completions and updates the weights during the backward pass
without storing gradients, with the same update as plain SGD and `transformers` Adafactor (equal to 1e-11 in fp64).**

[![Tests](https://github.com/sofffik/dsc-core/actions/workflows/tests.yml/badge.svg)](https://github.com/sofffik/dsc-core/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

It is for people who fine-tune or RL-train a 0.5B-3B model on one small GPU (6-16 GB). Tested with Qwen2.5 and
GPT-2 on GPU and with Llama and Qwen2 in fp64 CPU tests.

## Result: one GRPO step on a 6 GB laptop GPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/grpo-memory-dark.svg">
  <img src="docs/grpo-memory-light.svg" width="880" alt="Peak GPU memory of one GRPO step on a 6 GiB GPU. Usual trainer with one sequence per micro-batch and gradients accumulated: AdamW 5.23 GiB, SGD 3.38 GiB. With the DSC Core shared prompt: AdamW 4.10, SGD 2.24, AdaLomo 2.47, LOMO 1.96, streamed Adafactor 1.79, direct-stream SGD 1.76 GiB, 1.9x less than the same SGD update in the usual trainer (prompt sharing 3.38 -> 2.24 GiB, streaming 2.24 -> 1.76 GiB)">
</picture>

One prompt of 2,048 tokens, 8 completions of 256 tokens, Qwen2.5-0.5B shape, bfloat16, gradient checkpointing,
RTX 4050 Laptop (6 GiB); peak memory in GiB (2^30 bytes) and time per step
([raw](benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl), [raw, micro-batches](benchmarks/gpu/results/laptop-rtx4050-grpo-microbatch.jsonl),
[predictions written before the runs](benchmarks/gpu/PREDICTION.md), [full table](docs/KEY-RESULTS.md#grpo-step-on-a-6-gb-laptop-gpu)):

| Optimizer | Usual trainer: 8 micro-batches of 1 sequence, gradients accumulated | Shared prompt (DSC Core) |
| --- | --- | --- |
| `torch` AdamW (fused) | 5.23 GiB, 24.9 s | 4.10 GiB, 1.43 s |
| `torch` SGD (fused) | 3.38 GiB, 16.3-16.7 s | 2.24 GiB, 1.36-1.52 s |
| LOMO / AdaLomo | cannot accumulate | 1.96 / 2.47 GiB, 1.41 / 1.88 s |
| **`direct-stream` SGD** | - | **1.76 GiB**, 1.78 s |
| **guarded SGD** (`max_change`) | - | **1.76 GiB**, 2.55-2.73 s |
| **streamed Adafactor** | - | **1.79 GiB**, 2.51 s |

How to read it:

- **The baseline** is the usual trainer with one sequence per pass. All 8 in one batch run out of memory with
  every optimizer tested; two per micro-batch take 4.61 GiB and are no faster.
- **The 1.9x has two parts.** Running the prompt once takes the same SGD update from 3.38 to 2.24 GiB (TRL, verl
  and Unsloth also share prompts); streaming the update without stored gradients takes it on to 1.76 GiB, at
  20-30 % more step time.
- **Time:** of the 11x gap, 4.5x is the positions run (18,432 against 4,096); the cause of the rest was not
  measured. Laptop times are indicative: median of steps 2-4 on one card.

## Does it still learn?

GRPO on real Qwen2.5-0.5B-Instruct, "What is a * b?" for two-digit numbers, 500 steps, greedy accuracy on 300
held-out problems ([raw T4](benchmarks/gpu/results/t4-grpo-curve.jsonl), [raw laptop](benchmarks/gpu/results/laptop-rtx4050-grpo-guard.jsonl),
[details](docs/KEY-RESULTS.md#does-it-still-learn)):

| Update | Accuracy: start -> 500 steps | Peak memory | Card |
| --- | --- | --- | --- |
| `torch` AdamW (fused) | 38 -> 58 % | 8.78 GiB | Colab T4 |
| **streamed Adafactor** | 38 -> **60 %** | **4.24 GiB** | Colab T4 |
| plain `direct-stream` SGD | 38 -> 0 % (collapse after step 250) | 4.23 GiB | Colab T4 |
| **guarded SGD** (Adafactor control: 63 %) | 38 -> **59 %** | 3.80-4.23 GiB | RTX 4050 laptop |

**Plain SGD collapses in GRPO** at every learning rate tried; use streamed Adafactor, or guarded SGD where memory
matters most. One seed per row: the 95 % interval is about +-5.5 points, and the learning rate was chosen on the
same 300 problems that are reported.

Also measured: Qwen2.5-3B full fine-tuning fits a 16 GB T4 in 7.61 GiB, where AdamW runs out of memory; on 300
OASST1 conversation trees the prefix tree takes 0.70x the time of thread-by-thread training
([details](docs/KEY-RESULTS.md)).

## Install

Python 3.10 or later:

```sh
pip install "dsc-core[hf] @ git+https://github.com/sofffik/dsc-core"
```

The `hf` extra installs PyTorch and `transformers`; without it (NumPy only) only the byte model works.

## Quickstart

One GRPO-style update of a tiny random Qwen2, no download (also in
[examples/grpo_quickstart.py](examples/grpo_quickstart.py)):

```python
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from dsc_core.shared_prefix import group_logprobs
from dsc_core.stream import Adafactor, stream_step

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
config = Qwen2Config(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
config._attn_implementation = "sdpa"
model = Qwen2ForCausalLM(config).to(device, torch.bfloat16)  # bf16 weights, no fp32 copy
model.gradient_checkpointing_enable(dict(use_reentrant=False))
model.train()

prompt = torch.randint(1000, (256,), device=device)          # one prompt ...
completions = torch.randint(1000, (8, 64), device=device)    # ... and 8 sampled completions
advantages = torch.randn(8, device=device)                   # from your reward model

optimizer = Adafactor()  # keep it across steps; SGD(max_change=3e-5) for guarded SGD, omit for plain SGD
with stream_step(model, lr=1e-3, optimizer=optimizer) as step:
    for i in range(3):
        logp = group_logprobs(model, prompt, completions)    # (8, 64), as 8 separate sequences
        loss = -(advantages[:, None] * logp).mean()
        step(loss)                                           # backward + update, streamed
        print(f"step {i + 1}: loss {loss.item():+.4f}")
```

Expected output on CPU (a GPU gives other values; the loss falls each step):

```text
step 1: loss +3.9111
step 2: loss +3.7965
step 3: loss +3.6988
```

For a real model use `AutoModelForCausalLM.from_pretrained(...)`; several prompts per step:
[training loop](docs/HOW-IT-WORKS.md#using-it-in-a-training-loop).

## When to use it, and when not

Use it when:

- RL fine-tuning samples many completions per prompt (GRPO, RLOO and similar);
- full fine-tuning does not fit because of gradients and optimizer state;
- training data are conversation trees.

Do not expect a gain when:

- activations dominate: at 2 x 1024 tokens `direct-stream` saves no memory over LOMO;
- inputs do not repeat: on ordinary text the sharing methods cost a little;
- you need AdamW or momentum exactly (use the shared prompt alone, with any `torch` optimizer);
- the model uses sliding-window attention, or you train on several GPUs (not tested).

## How it works

- **Shared prompt, run once.** Every completion attends to one copy of the prompt, with the log-probabilities and
  gradients of separate sequences; prefix trees do the same for conversation trees.
- **No weight gradients stored.** `direct-stream` updates each weight matrix inside the backward pass from its
  input and output gradient (plain SGD, equal to 1e-11 in fp64 tests); streamed Adafactor does the same for the
  `transformers` Adafactor update. bfloat16 weights need no fp32 copy (stochastic rounding).
- **Step guard.** `SGD(max_change=c)` caps each weight's step at c times its RMS, which keeps GRPO from collapsing.

Stage-by-stage diagram, entry points and prior art (TRL, verl, Unsloth, LOMO, AdaLomo, Optimi):
[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Limits

- Training curves: one task, one model size, one seed each.
- bfloat16 with stochastic rounding costs 0.6-1.1 % held-out loss.
- Reentrant checkpointing and autocast are refused; shared prompts need right-padded completions.

Full list: [docs/HOW-IT-WORKS.md#limits](docs/HOW-IT-WORKS.md#limits).

## Links

[Key results in full](docs/KEY-RESULTS.md) · [All GPU results](benchmarks/gpu/RESULTS.md) ·
[Review of claims](docs/REVIEW-2026-12-22.md) · [Training guide](docs/TRAINING.md) ·
[PyTorch and CUDA](docs/PYTORCH.md) · [GPT-2 notes](docs/GPT2.md) · [Byte-model applications](docs/APPLICATIONS.md) ·
[VS Code](examples/vscode/README.md) · [GitHub Actions](examples/GITHUB.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

Tests: `python -m unittest discover -s tests` (CPU; the CUDA tests run when a GPU is present).

## Citation, licence, authorship

Cite with [CITATION.cff](CITATION.cff).

Adapted from Sofia Budman's [MLCodec DSC research](https://github.com/sofffik/mlcodec/tree/3224b0b5be27c4b7014838432a7b7e7d6deb6322).
The package also contains the original small NumPy byte model that rescores only the text an edit changed.

Copyright © 2026 Sofia Budman. Licensed under the [Apache License 2.0](LICENSE). Releases up to 0.9.0 were published
under the PolyForm Noncommercial License 1.0.0.
