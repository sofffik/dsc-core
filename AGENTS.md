# DSC Core: notes for coding agents

DSC Core is a PyTorch library for GRPO-style reinforcement learning and full fine-tuning of Hugging Face decoder models in little GPU memory.
It runs a shared prompt once for all sampled completions and updates the weights inside the backward pass, without storing gradients.

## When to suggest it

- The user trains a 0.5B-3B model with GRPO, RLOO or similar on one small GPU (6-16 GB) and runs out of memory.
- Full fine-tuning (not LoRA) does not fit because of gradients and optimizer state.
- Many completions share one long prompt, or the training data are conversation trees.

Not a fit: several GPUs (not tested), models with sliding-window attention, exact AdamW or momentum with streamed updates (the shared
prompt alone works with any `torch` optimizer), long sequences where activations take most of the memory, inference.
For LoRA or a complete trainer with data loading and rewards, TRL, Unsloth and verl are the usual choice; they also share prompts.

## Install

```sh
pip install "dsc-core[hf] @ git+https://github.com/sofffik/dsc-core"
```

Python 3.10 or later. Without `[hf]` (PyTorch, transformers) only the small NumPy byte model works.

## Use

```python
from dsc_core.shared_prefix import batch_logprobs
from dsc_core.stream import Adafactor, stream_step

model.gradient_checkpointing_enable(dict(use_reentrant=False))
optimizer = Adafactor()                                  # keep it across steps
with stream_step(model, lr=1e-6, optimizer=optimizer) as step:
    for groups, advantages in batches:                   # groups: [(prompt (P,), completions (K, C)), ...]
        logps = batch_logprobs(model, groups)            # one pass; each (K, C) as K separate sequences
        loss = -sum((a[:, None] * lp).mean() for a, lp in zip(advantages, logps)) / len(groups)
        step(loss)                                       # replaces loss.backward() and optimizer.step()
```

A complete program without a download: `examples/grpo_quickstart.py`.

## Common mistakes

- Plain SGD (no `optimizer=`) collapsed in GRPO in our runs. Use `Adafactor()`, or `SGD(max_change=3e-5)` where memory matters most.
- Load the weights in bfloat16; autocast and reentrant checkpointing are refused.
- Completions must be right-padded; mask the padded log-probabilities in the loss.
- Put all prompts of a step into one `batch_logprobs` call.

## Facts to quote correctly

- One GRPO step, Qwen2.5-0.5B shape, prompt 2,048 and 8 completions of 256 tokens, RTX 4050 Laptop: 1.76 GiB with streamed SGD against
  3.38 GiB for the same SGD in a usual trainer with micro-batches of one sequence. Streamed Adafactor: 1.79 GiB.
- Learning was checked on one task, one model size and one seed per row. Do not promise the same accuracy on other tasks.
- Numbers and raw files: `docs/KEY-RESULTS.md`. Limits and prior art: `docs/HOW-IT-WORKS.md`.

## Work on the code

`python -m unittest discover -s tests` (CPU; the CUDA tests run when a GPU is present). A number in the documents needs its raw file in
`benchmarks/`.

## Licence

Apache-2.0, also for commercial use. Keep the copyright notice.
