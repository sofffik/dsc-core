# Changelog

## 0.11.1 (2026-12-30)

- Published on PyPI: `pip install dsc-core`.
- Fixed on Windows: the score cache raised `PermissionError` when another process was writing or reading the same record. Nothing else in the code changed since 0.11.0.

## 0.11.0 (2026-12-24)

- `batch_logprobs` takes the prompts of a whole step in one pass.
- `SGD(max_change=...)` adds a step guard.
- `prefix.tree_of` builds conversation trees from threads of different length.
- Streamed Adafactor handles parameters with more than two dimensions, and large models take less time per step.
- Fixed: stochastic rounding keeps NaN a NaN and uses a new seed for every `stream_step` context.
- The automatic tests on GitHub now install `transformers`, so the tests of shared prompts and streamed updates run there too.

## 0.10.0 (2026-12-22)

- Shared prompts and prefix trees work with `transformers` decoders without sliding-window layers, not only GPT-2.
- New `dsc_core.stream`: updates weights inside the backward pass, with SGD or streamed Adafactor.
- New `dsc_core.shared_prefix`: `group_logprobs` and `tree_loss`.
- New install extra `hf`. The old name `gpt2` still works.
- Licence changed from PolyForm Noncommercial 1.0.0 to Apache-2.0. Releases up to 0.9.0 keep their licence.

## 0.9.0 (2026-12-21)

- Shared GPT-2 prefixes on CPU, compared with LOMO and Optimi.

## 0.8.1 (2026-12-21)

- Automatic SGD choice calibrated on 32, 64 and 128 token measurements.

## 0.8.0 (2026-12-21)

- Automatic update choice and AdamW for GPT-2.

## 0.7.0 (2026-12-21)

- Direct GPT-2 updates on CPU and optional writable weights.

## 0.6.0 (2026-12-21)

- SGD inside the backward pass and faster input planning.

## 0.5.0 (2026-12-21)

- Optional GPT-2 batch planning with a CPU preview.

## 0.4.0 (2026-12-21)

- GPT-2 fine-tuning on local files, with saved checkpoints that can be reused.

## 0.3.0 (2026-12-21)

- Training of pretrained GPT-2.

## 0.2.2 (2026-12-21)

- Better handling of data with rare repetitions.

## 0.2.1 (2026-12-21)

- Faster training of the small local Transformer.

## 0.2.0 (2026-12-21)

- First version: small NumPy and PyTorch byte models with reuse of scores between Git versions.
