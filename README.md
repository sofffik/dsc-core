# DSC Core 0.9.0

**Dynamic Structural Compression for repeated text and code.** DSC Core avoids some repeated work when text or training examples repeat. It contains a small NumPy byte model that, after an edit, rescores only the positions whose 16-byte window changed (also after text moves), and tools for GPT-2 training in PyTorch: repeated rows run once, shared prefixes run once, and plain SGD can update weights without building dense gradients. Most of these are known techniques (see [Prior art](#prior-art)). The evidence is reviewed in [docs/REVIEW-2026-12-22.md](docs/REVIEW-2026-12-22.md).

## Install

Python 3.10 or later, with PyTorch and Transformers for GPT-2:

```sh
pip install "dsc-core[gpt2] @ git+https://github.com/sofffik/dsc-core@gpu-comparisons"
```

From a checkout: `pip install .` (NumPy only), `pip install ".[torch]"` or `pip install ".[gpt2]"`.

## Example

A tiny random GPT-2, no download, on CPU. The second four rows repeat the first four. Shortened from [examples/quickstart.py](examples/quickstart.py), which also uses CUDA when available.

```python
import torch; from transformers import GPT2Config, GPT2LMHeadModel
from dsc_core.causal import causal_loss_stats; from dsc_core.sgd import sgd_step
config = GPT2Config(vocab_size=257, n_positions=128, n_embd=64, n_layer=2, n_head=4)
config._attn_implementation = "sdpa"
model = GPT2LMHeadModel(config).eval()
tokens = torch.randint(257, (4, 65)).repeat(2, 1)  # 8 rows, 4 distinct
with sgd_step(model, 1e-3, "in-backward") as step:  # SGD during the backward pass
    loss, encoded, positions = causal_loss_stats(model, tokens, "adaptive")
    step(loss)
print(loss.item(), encoded, positions)  # encoded: rows actually run
```

## What is measured

Times are for the setting shown and should not be added together.

### GPU: Tesla T4 (package 0.2.1, 1.43 M parameter byte model)

| Claim | Setting | Trials | Device |
| --- | --- | --- | --- |
| `fast-auto` took 41-42% less time than the full baseline | batches 256 and 1024, 26-28% repeated rows (same offset in C revisions) | 6 | T4 |
| 16-19% less time, from the faster execution path; grouping skipped no rows | same model, random rows | 6 | T4 |

### GPU: RTX 4050 laptop, 6 GB (GPT-2 small shape, random weights, byte tokens)

Time per step, as a ratio (below 1 is faster). Details and raw runs: [benchmarks/gpu/RESULTS.md](benchmarks/gpu/RESULTS.md). The [predictions](benchmarks/gpu/PREDICTION.md) were written before the runs.

| Claim | Setting | Trials | Device |
| --- | --- | --- | --- |
| `direct`: 0.962 (text) / 0.953 (code) of fused `torch` SGD | 2 rows x 1024 tokens, no repeats | 3 seeds | RTX 4050 |
| `in-backward`: 0.980 / 0.980; LOMO: 0.987 / 0.979; Optimi SGD: 0.980 / 0.989 | same | 3 seeds | RTX 4050 |
| bf16 autocast AdamW: 0.552 / 0.560 of fused `torch` SGD (not a DSC method) | same | 3 seeds | RTX 4050 |
| DSC grouped: 0.782; `torch.unique`: 0.821 (ratio to all rows) | 4 x 512, 27% repeated rows, fused AdamW | 3 seeds | RTX 4050 |
| DSC prefix tree: 0.551; plain shared prefix: 0.534 | 4 x 512, 384 tokens shared | 3 seeds | RTX 4050 |
| DSC prefix tree: 0.426; plain shared prefix: 0.454 | 4 x 512, 448 tokens shared | 3 seeds | RTX 4050 |
| DSC prefix tree: 0.991; DSC grouped: 1.019 (no gain) | 4 x 512, ordinary text | 3 seeds | RTX 4050 |

A Tesla T4 run with real GPT-2 weights is pending.

### CPU

| Claim | Setting | Trials | Device |
| --- | --- | --- | --- |
| Edit rescoring reused 79.87% of scores; 1.630 s vs 7.519 s for full rescoring | 16-byte-window byte model, 45 real edits | median per edit | CPU |
| GPT-2 `--update auto`: 60.14 s vs 87.95 s, peak memory 20.6% lower | 100 steps, 8 x 16 tokens, vs `torch.optim.SGD(foreach=False)` | 1 per method | CPU, 4 threads |
| Direct SGD: 196 vs 140 target tokens/s for plain PyTorch | 8 x 16, 2 timed steps after 1 warm-up | 6 | CPU |
| Prefix sharing with direct SGD: 2.44 s vs 3.56 s for Optimi | 8 x 16, 12 of 16 tokens shared by construction, 6 updates | 2 | CPU |
| Prefix sharing on 51 real revisions: up to 4.90% fewer positions at 16 tokens, 0% at 512 | position counts only, no timing | n/a | CPU |
| Byte-model `fast-auto`: 19-20% less time than `auto` | 36 steps | 4 seeds | CPU |

## Limits

- The older GPT-2 timings are CPU measurements at 8 rows x 16 tokens. They say little about training at 512-4096 tokens.
- Their reference, `foreach=False` SGD, is the slowest PyTorch SGD. Several rest on one or two short runs.
- `direct` is plain SGD only, fp32 or fp64. `direct` and `prefix` refuse mixed precision, which was about 1.8x faster on the RTX 4050.
- Memory: on a 6 GB RTX 4050, `in-backward` and `direct` train GPT-2 large (fp32) where fused `torch` SGD runs out of memory; `direct` needs 5-25 % less than LOMO / Optimi at 1 x 128 tokens. At 2 x 1024 tokens nothing saves memory without gradient checkpointing and a chunked loss, and `direct` refuses both. `direct-stream` (this branch) accepts them and needed 17-39 % less peak memory than LOMO at 1 x 128 tokens with checkpointing, 0-4 % less at 2 x 1024.
- Repeated-input methods (grouping, prefix sharing, edit reuse) only help when inputs repeat.
- `prefix` is limited to 4,096 inputs and 1,024 tree nodes.
- On the file-revision input test, two of three seeds were 5x slower for `torch.unique` and the plain shared prefix; the cause is not confirmed.
- On this branch `direct` and `prefix` also run on CUDA; `main` restricts them to CPU.
- The byte model measures how surprising text is to it. It cannot tell whether a patch is correct or write code.

## Prior art

- Direct and in-backward updates, shared prefixes and row grouping are known techniques; Torch7 already applied the direct update to shared weights, so the tied embedding/head handling is not new either.
- [LOMO](https://github.com/OpenLMLab/LOMO): updates parameters during the backward pass to save memory.
- [Optimi](https://github.com/warner-benjamin/optimi): optimizers with gradient release.
- [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html): optimizer step in backward.
- Torch7 `accUpdateGradParameters`: the same direct update without a dense gradient, shared weights included.
- FORGE (arXiv 2606.22932): fused updates in GPU tiles; excludes the tied weight.
- Tree Training (arXiv 2511.00413): reuses shared prefixes in training.
- [PrefixFlow](https://arxiv.org/abs/2606.01143) (arXiv 2606.01143): computes a shared prefix once, using cached keys and values with one delayed backward pass.
- Prefix Grouper (2025): shared-prefix training.

## More

[Applications](docs/APPLICATIONS.md) · [Training guide](docs/TRAINING.md) · [GPT-2](docs/GPT2.md) · [PyTorch and CUDA](docs/PYTORCH.md) · [CPU measurements](benchmarks/README.md) · [VS Code](examples/vscode/README.md) · [GitHub Actions](examples/GITHUB.md)

Tests: `python -m pytest -q tests`.

## Origin and terms

Adapted from Sofia Budman's [MLCodec DSC research](https://github.com/sofffik/mlcodec/tree/3224b0b5be27c4b7014838432a7b7e7d6deb6322). This extraction focuses on local prediction reuse and training. Other DSC research directions remain separate.

Copyright © 2026 Sofia Budman. See [LICENSE.md](LICENSE.md) for PolyForm Noncommercial 1.0.0 and [COMMERCIAL.md](COMMERCIAL.md) for the author's commercial licensing notice.
