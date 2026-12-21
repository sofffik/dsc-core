# GPT-2 on CPU with PyTorch SGD, LOMO, Optimi and DSC Core

Which part helps when the inputs differ? We measured two changes separately. Direct SGD updates large weight matrices without first writing a full gradient for each one. Prefix sharing runs the common start of several examples once, even when every ending is different. [Try the two-file example](../docs/GPT2.md#shared-prefixes-on-cpu) before choosing a method.

## Results on this CPU

The strongest result came from examples with a shared start. DSC processed 257 positions for 768 targets. Median training time fell from **6.10 seconds with whole-row DSC to 2.44 seconds with prefix sharing**. With the same 257 positions, the fastest external optimizer was Optimi at 3.56 seconds. DSC took about 32% less time in that comparison and finished first in both trials. Their peak memory use was essentially equal.

| Update method | Unique, seconds | Shared, seconds | Shared, targets/s | Shared, peak MiB |
| --- | ---: | ---: | ---: | ---: |
| PyTorch SGD | 8.057 | 9.736 | 78.9 | 1,761.8 |
| LOMO | 10.133 | 10.042 | 76.5 | 1,508.4 |
| Optimi | 7.719 | 7.492 | 102.5 | 1,508.5 |
| DSC blocks only | 10.058 | 6.485 | 118.4 | 1,508.8 |
| DSC direct | 9.086 | 6.098 | 126.0 | 1,383.5 |
| DSC direct + prefix | 5.614 | 2.439 | 314.9 | 1,383.3 |
| PyTorch SGD + DSC prefix | — | 4.113 | 186.7 | 1,677.5 |
| LOMO + DSC prefix | — | 3.999 | 192.1 | 1,383.2 |
| Optimi + DSC prefix | — | 3.565 | 215.5 | 1,383.4 |

On unique inputs the two DSC configurations performed the same matrix updates on all 768 positions. Their measured medians differed by 3.47 seconds. Even the PyTorch reference on the shared workload took 12.68 and 6.79 seconds in the two trials. This variability makes the unique-input speed ranking inconclusive. The direct path consistently used less peak memory than the blocks-only path, about 125 MiB less on both workloads. The timing advantage of handling the tied matrix alone is uncertain.

All 30 runs matched their corresponding PyTorch reference on every top prediction checked. The largest absolute gap in a step mean or held-out mean was below 0.0000027 nats. The largest individual test-token gap was below 0.000077 nats. In a separate [two-file smoke test](../docs/GPT2.md#try-the-two-example-files), the saved prefix and ordinary SGD checkpoints agreed within an absolute difference of 5.97 × 10⁻⁸ across all 124,439,808 parameters after one update. The reference used the same command with `--method baseline --update standard` and a separate output directory.

## How to read the comparison

The recorded runs used PyTorch 2.16.0+cpu and Transformers 4.57.6. All methods start with the [same public GPT-2 small weights](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). We train all 124,439,808 parameters in float32 on Linux with four CPU threads, SDPA attention, dropout disabled and the KV cache off. Each run uses plain SGD at 0.00005 without clipping, momentum or weight decay. The reference is `torch.optim.SGD(foreach=False)`. There are six updates of eight rows with 16 inputs and 16 next-token targets per row. No examples move between batches. Both workloads have eight distinct input rows at each step.

- **Unique** uses real fragments from four Python files in this repository. The fixed sample has insufficient overlap for a prefix tree. DSC direct and DSC prefix execute the same updates. The difference between their times is a useful warning about run-to-run variation.
- **Shared** is a constructed test of branching. We take the first 12 input tokens of a batch’s first row and attach eight distinct four-token endings plus their next labels. Some endings share additional tokens. These constructed examples test speed and numerical agreement. They do not establish model quality on real instructions.
- **Matched sharing** gives PyTorch, [OpenLMLab LOMO 0.1.1](https://pypi.org/project/lomo-optim/0.1.1/) and [Optimi 0.3.4](https://optimi.benjaminwarner.dev/gradient_release/) exactly the same DSC prefix computation. Comparing with those three rows isolates the update method. LOMO uses `fused_backward`. Optimi uses `gradient_release=True` with foreach and Triton disabled. These are specific CPU settings. Other implementations and hardware can give different results.
- **Blocks only** is an internal measurement. DSC directly updates the four projections of each GPT-2 block and leaves the tied embedding and output weight to ordinary autograd and SGD. **Direct** also updates that shared weight using its input and output contributions. It uses the same whole-row adaptive algorithm as 0.8.1. **Prefix** adds tree sharing to direct updates.

Each method runs in a fresh process, once in the listed order and once in reverse. Each worker loads the checkpoint, touches weights with a no-gradient forward pass on separate validation data and resolves optimizer imports before timing. The timer includes the initial private weight copy, optimizer setup, planning on prepared batches, forward passes, losses, backward passes, updates and cleanup. It excludes process startup, tokenization, loading the checkpoint, validation and saving. Peak RSS is the larger process high-water mark through training, including imports and model loading. Two trials can expose variability but cannot establish a reliable small speed difference.

The held-out check uses the same 128 next-token targets from `dsc_core/cli.py` after each run. The script compares each step’s mean loss and final mean test loss to plain PyTorch on that workload. The tolerance is 0.001 nats. It also reports the largest difference for an individual test token and counts changes to the highest-scoring token. Repeating the check does not double the number of distinct test targets. Speed is reported separately from numerical agreement. A slow but correct run passes.

The scripts use third-party optimizers directly. These timings were collected by the DSC project. Independent replication is welcome. [DPO prefix sharing](https://arxiv.org/abs/2410.20305) and [Tree Training](https://arxiv.org/abs/2511.00413) describe earlier shared-prefix training methods. The [FORGE project](https://github.com/dk4248/FORGE) targets CUDA and its published approach leaves tied weights to the standard optimizer. We did not time FORGE, DPO or Tree Training. The blocks-only experiment measures our own CPU implementation.

## Real revision histories

How often do shared beginnings help on unmodified files? We scanned all 51 verified snapshots of six MLCodec source files. Each path formed its own group. Every setting retained 1,040,901 next-token targets, including incomplete final chunks. These are counts of positions entering the model. They do not measure elapsed time.

| Tokens per row | Adaptive in order | Prefix in order | Adaptive auto | Prefix auto | Additional reduction with auto |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 762,438 | 745,176 | 720,550 | 685,268 | 4.90% |
| 64 | 775,026 | 771,156 | 750,258 | 741,013 | 1.23% |
| 128 | 777,571 | 774,041 | 755,939 | 749,799 | 0.81% |
| 256 | 780,643 | 779,033 | 759,907 | 758,572 | 0.18% |
| 512 | 786,531 | 786,531 | 763,491 | 763,491 | 0.00% |

At 16 tokens, prefix sharing saved 2.26% beyond adaptive grouping without changing order. Allowing each method to reorder nearby examples increased the difference to 4.90%. At 512 tokens there was no gain. On four different Python files from DSC itself, the 16-token auto plans encoded 13,706 positions with adaptive and 12,776 with prefix. Starting at 128 tokens, both methods encoded all 13,802 positions. Use the preview on your files. Keep the default method where there is little additional sharing, and evaluate model quality separately when reordering batches.

## Reproduce

Read [the raw 30 runs](gpt-compete-cpu.json) with Python alone. Run the remaining commands from the source root in a clean Python 3.12 environment on Linux. The two extra optimizer packages are needed only for this benchmark. The script verifies the checkpoint and runs the methods sequentially.

```sh
python benchmarks/check_compete.py benchmarks/gpt-compete-cpu.json
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0'
python -m pip install ".[gpt2]"
python -m pip install --only-binary=:all: --no-deps --require-hashes -r benchmarks/competitors.txt
python -I benchmarks/gpt_compete.py --model-dir ../gpt2-local --download > fresh.json
python benchmarks/check_compete.py fresh.json
```

For a shorter pipeline check, add `--smoke` to both the runner and the checker. The checker verifies the protocol, dataset hashes, position counts, order, mean loss differences and medians. Use [the GitHub workflow](../.github/workflows/gpt2.yml) for a fresh six-step comparison on another CPU. Its job summary includes both workloads and its logs include the raw trials.

To reproduce the [position scan](gpt-prefix-scan-cpu.json), supply a full clone or [verified snapshots](README.md#how-to-reproduce-the-measurements). The scanner uses the pinned tokenizer and the same preview as the training command.

```sh
python benchmarks/gpt_prefix_scan.py --repo ../mlcodec-history --model-dir ../gpt2-local > prefix-scan.json
```
