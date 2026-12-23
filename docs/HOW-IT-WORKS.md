# How DSC Core works, limits and prior art

The [README](../README.md) gives the short version. Measurements behind every number: [KEY-RESULTS.md](KEY-RESULTS.md).

## The parts

DSC (Dynamic Structural Compression) avoids work that repeats. For training this means three things that combine:

- **Shared prompt, run once.** In GRPO/PPO a prompt has 8-64 sampled completions. DSC Core runs the prompt once
  and lets every completion attend to it, with the log-probabilities and gradients of separate sequences. Prefix
  trees do the same for conversation trees. Tested with Qwen2.5 and GPT-2 on GPU and with Llama and Qwen2 in fp64
  CPU tests; written for `transformers` decoders with standard attention.
- **No weight gradients stored.** `direct-stream` updates every weight matrix inside the backward pass from its
  input and output gradient, so no gradient tensor is ever built, also with gradient checkpointing. It is the
  plain SGD update (equal to 1e-11 in fp64 tests).
- **Adaptive update in SGD memory.** A streamed Adafactor gives the `transformers` Adafactor update (no momentum)
  without storing gradients; bfloat16 weights need no fp32 copy (unbiased stochastic rounding).
- **Step guard for SGD.** `SGD(max_change=c)` limits each weight's step to c times the weight's RMS, inside the
  stream (LARC's clipping mode per weight). It is a different update from plain SGD; it keeps GRPO from
  collapsing where plain SGD does.

## One step, stage by stage

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="grpo-example-dark.svg">
  <img src="grpo-example-light.svg" width="880" alt="One GRPO step, stage by stage: rollout of 8 completions, forward, backward and peak memory, the same SGD update in both lanes. The usual trainer copies the prompt 8 times, runs one sequence per micro-batch and keeps every gradient until one optimizer step, peaking at 3.38 GiB; DSC Core runs the prompt once and updates each layer the moment its gradient exists, peaking at 1.76 GiB; with the same shared prompt AdamW needs 4.10 GiB, AdaLomo 2.47 GiB, LOMO 1.96 GiB">
</picture>

The usual trainer copies the prompt for every completion, runs one sequence per micro-batch and keeps every
weight gradient until the optimizer step (3.38 GiB with SGD in the measured setting). DSC Core runs the prompt once
and updates each layer the moment its gradient exists (1.76 GiB, same SGD update).

## Using it in a training loop

```python
from dsc_core.shared_prefix import batch_logprobs
from dsc_core.stream import SGD, Adafactor, stream_step

model.gradient_checkpointing_enable(dict(use_reentrant=False))
optimizer = Adafactor()                                  # or SGD(max_change=3e-5); omit for plain SGD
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

## Limits

- Training curves: one task, one model size, one seed each (95 % interval about +-5.5 points per value), learning
  rates chosen on the reported problems. Plain `direct-stream` SGD collapses in GRPO; use streamed Adafactor, or
  guarded SGD where memory matters most.
- Reproducibility: bfloat16 stochastic rounding draws from its own generator, seeded per `stream_step` context
  from a process-wide counter. A run resumed from a checkpoint restarts the counter, so it draws different noise
  than the uninterrupted run (the expected update is the same).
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

Each part has close relatives; what this package adds is that they run together, as the same updates (equal to
1e-11 in fp64 tests), on the decoders tested.

- Shared prompts in RL training: TRL AsyncGRPO tree packing, Unsloth, verl and [Prefix Grouper](https://arxiv.org/abs/2506.05433)
  already ship it; Tree Training (arXiv 2511.00413) and PrefixFlow (arXiv 2606.01143) report larger speedups.
- Step guard: LARC's clipping mode; LOMO (arXiv 2306.09782) notes that global clipping needs a second backward and
  suggests group-wise norms, and AdaLomo normalises grouped updates. The guard applies this per weight inside the
  stream; it is not new.
- Updates in the backward pass: [LOMO / AdaLomo](https://github.com/OpenLMLab/LOMO), [Optimi](https://github.com/warner-benjamin/optimi),
  the [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html);
  they form each layer's dense gradient, which `direct-stream` does not. Torch7's `accUpdateGradParameters`
  applied the same direct update; GRASS (arXiv 2406.17660) and FORGE (arXiv 2606.22932) also avoid dense gradients.
- The `transformers` Adafactor update applied from layer factors without the dense gradient was not found published
  (search of 2026-12-22; absence is not proof).

A longer review of the claims and prior art: [REVIEW-2026-12-22.md](REVIEW-2026-12-22.md).
