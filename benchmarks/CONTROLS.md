# Does DSC help when repeated windows are rare?

A string can contain repeated words without repeating a complete 16-byte input window. Only identical windows in the same minibatch can share training work. Reducing the cost of the last attention layer can still help even when every example is unique.

## Comparison design

The [control model](torch_reference.py) uses PyTorch's [TransformerEncoderLayer](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) and multi-head attention. It has its own forward pass and shares no Transformer code with DSC. The benchmark copies each starting parameter by role, uses the same sampler and packed transport, and evaluates all final weights through the same full-window scorer. CPU tests compare logits and every parameter gradient in float64 for one and three layers. This is a comparison against a separately implemented reference within this project. No outside laboratory has replicated these results.

| Method | What it tests |
| --- | --- |
| torch-loop | All positions, [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) with per-tensor updates |
| torch-foreach | Same model, AdamW foreach operations |
| torch-fused | Same model, fused AdamW |
| torch-last | Standard multi-head attention for only the last query of the final block, fused AdamW |
| torch-unique | torch-last plus exact row grouping via `torch.unique(dim=0)` with the same threshold |
| fast-auto | Previous DSC Core 0.2.1 training path |
| direct | DSC with a separate final query projection and fused AdamW, no grouping |
| adaptive | The direct path plus exact grouping and a low-cost screen on random batches |

The [training comparison](controls.py) uses one CPU thread, 1,434,304 float32 parameters, 10 AdamW updates per run, learning rate 0.0003, batch size 64 and seeds 71–78. Each method takes each position once per set of eight seeds. Every ordered pair occurs once as consecutive methods. Timing includes the optimizer, sampling, packing, transfers and training. Model construction, warm-up and validation are outside the timer. For GPU runs the timer synchronizes at both boundaries.

Each of the three workloads is measured separately. Random and aligned use four pinned revisions of `src_c/fdl4.c` and a separate 512-target slice of `src_c/fdli.c`. Aligned samples shared offsets and omits suffixes beyond the shortest file. Noise uses a deterministic 1 MiB stream of uniform bytes and a separate validation stream. Before timing, an independent count of exact byte strings determines how many rows each method should encode. Every target retains its weight, including different labels for identical contexts.

## Training results

See [raw trial records](controls-cpu.json). The timing table below reports medians in seconds. Lower is better.

| Method | Random C, 4.90% repeats | Random bytes, 0% repeats | Aligned C, 25.41% repeats |
| --- | ---: | ---: | ---: |
| torch-loop | 1.3854 | 1.3460 | 1.4195 |
| torch-foreach | 1.3611 | 1.3227 | 1.4058 |
| torch-fused | 1.4495 | 1.3829 | 1.3443 |
| torch-last | **0.9638** | **1.0036** | 1.0083 |
| torch-unique | 1.0164 | 1.0533 | 0.7448 |
| fast-auto | 1.0373 | 1.1347 | 0.7487 |
| direct | 1.0304 | 1.0180 | 0.9561 |
| adaptive | 1.0176 | 1.0312 | **0.7276** |

All 192 fits passed the count and loss checks. Each method saw 5,120 targets per workload across the eight seeds. The largest absolute difference in mean validation loss against either torch-loop or adaptive was below 0.000000064 nats per byte. This checks short-run numerical agreement. Training to a fixed validation quality would require a separate experiment.

**Rare repeats.** On random C, 4.90% of windows repeated, but no batch met the 12.5% grouping threshold. The adaptive path reduced median time by 1.9% versus fast-auto (5 of 8 wins). For random bytes with no duplicates the reduction was 9.1% (6 of 8). The change includes query projection and optimizer improvements. The screen alone saves microseconds. The strongest ungrouped torch-last reference was faster, with adaptive taking 5.6% and 2.8% longer, respectively. There is no demonstrated DSC advantage over that control on diverse inputs.

**Frequent repeats.** Adaptive saved 27.8% against torch-last and 23.9% against direct (8 of 8 wins for each). Against torch-unique, which also groups identical rows, the reduction was only 2.3% (5 of 8). These data support grouping on related revisions. They provide little evidence for a speed advantage over other implementations of exact grouping.

Savings above use a ratio of median times. The JSON also reports the median of eight matched ratios. These statistics can differ. Treat small changes as uncertain, especially with mixed wins. This comparison covers one small model, one CPU environment and short training runs. It excludes graph compilation, mixed precision and distributed training.

## What the quick check saves

The old method sorts full windows to look for duplicates. The new screen sorts short tags first. A tag is the bitwise XOR of the first and last four bytes of a window. If more than seven eighths of the tags are distinct, too few windows can be identical to meet the threshold. All other batches go through the exact full-window comparison. Tags alone never authorize reuse.

[Screen timings](screen-cpu.json) isolate just the CPU grouping decision. Each of the following times is a median over six blocks of 100 batches on randomly sampled C revisions. Methods alternated order. Input generation, equality checks, training and optimizer updates are excluded.

| Batch | Actual duplicate rows | Original check | With screen | Speed ratio for this check |
| --- | ---: | ---: | ---: | ---: |
| 64 | 4.62% | 21.08 µs | 5.41 µs | 3.89× |
| 256 | 6.28% | 54.30 µs | 4.99 µs | 10.88× |
| 1024 | 7.88% | 128.61 µs | 9.59 µs | 13.40× |

The isolated check won all six pairs at each size on the random C data. With frequent repeats, paying for both checks can be slower. On aligned C inputs at batch size 1024, for instance, the extra check raised the median from 151.38 to 192.42 µs. The adaptive trainer therefore bypasses the screen for aligned inputs. Generated batches at 0%, 6.25%, 12.5% and 25% duplicate rows test both sides of the threshold. The two grouping implementations agreed on the encoded rows and inverse indices for all 10,800 tested batches.

## Reproduce

Use Python 3.10+ and a PyTorch build supporting fused AdamW on the test device. From the project root, [prepare the history](README.md) and run these commands. For the checked-in results, the same verified blobs were supplied via `--snapshots`.

```sh
python -m pip install ".[torch]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/screen.py --repo ../mlcodec-history --steps 100 --repeats 6 > screening.json
python benchmarks/controls.py --device cpu --repo ../mlcodec-history --steps 10 --batch-size 64 --repeats 8 > comparison.json
python benchmarks/check_controls.py comparison.json
```

Omitting the repository runs a synthetic Python demonstration alongside random bytes. GitHub Actions uses a shorter demonstration to catch regressions. Its timing table is diagnostic. The standalone [summary checker](check_controls.py) needs only the Python standard library and recomputes timings, wins and validation checks. No time threshold can fail CI.

[Run the eight methods in Colab](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Controls.ipynb) on a CUDA runtime. The default uses batch size 256 and 36 steps. For the CPU protocol use batch size 64 and 10 steps. The [earlier T4 trial](../docs/PYTORCH.md#tesla-t4-results-for-021) compared only the first four DSC modes from version 0.2.1.
