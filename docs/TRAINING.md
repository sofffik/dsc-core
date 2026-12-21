# Training with less repeated work

Use the same samples and optimizer when you compare methods. Keep a separate file for validation. The metric here is negative log likelihood in natural log units per predicted byte. Lower is better for byte prediction. This is a small CPU experiment with 35,072 parameters.

## Train every layer

Suppose the same 16 bytes occur ten times in one batch. The network receives the same input each time, but the next byte can differ. Grouped training evaluates that input once. It counts all ten answers when it updates the model.

For a group of size *k*, the derivative with respect to the logits is proportional to *k × predicted probabilities − target counts*. Divide by the size of the **original** batch. This gives the same mean cross-entropy gradient in exact arithmetic. Rounding order can change. The model has no dropout or cross-example operations. No cached gradient survives a weight update.

```sh
dsc-core train a.py b.py --validation heldout.py --method baseline -o ordinary.npz
dsc-core train a.py b.py --validation heldout.py --method adaptive -o shared.npz
```

- **baseline** calculates every sample separately.
- **grouped** always groups identical inputs.
- **auto** bypasses grouping for batches below 16 examples. For larger batches it checks exact equality and groups when at least 5% of rows can be removed. Checking costs time even when no duplicates are found.
- **fast** accumulates contributions by byte and uses matrix multiplication to calculate embedding gradients. There is no search for duplicate contexts. This is the CLI default for random sampling.
- **adaptive** uses the same faster gradient calculation and checks for duplicates. A batch of at least 16 examples must save at least one in eight rows to qualify. After a miss, it skips the next 15 checks. This is the Python training default and the CLI default for aligned sampling.

The faster kernel uses transient float64 histograms of 256 entries per context. It changes reduction order. The original path stays available for comparison. Explicitly select a method to reproduce an earlier run.

### Versions with similar byte offsets

```sh
dsc-core train v1.c v2.c v3.c v4.c --sampling aligned --method baseline --validation other.c -o control.npz
dsc-core train v1.c v2.c v3.c v4.c --sampling aligned --method adaptive --validation other.c -o grouped.npz
```

Aligned sampling chooses a byte offset and draws training examples at that offset from several files. It can bring duplicates into the same batch. A partial group uses a random subset. The CLI selects **adaptive** for this mode.

**This changes which examples the model sees.** Offsets end at the shortest file. Long tails are excluded and insertions can shift later passages. On this dataset the validation loss was worse with aligned sampling, 2.57643 versus 2.52807 with random sampling. Within each sampling scheme, grouping preserved the validation loss to rounding precision. Use a fixed quality target to evaluate a proposed sampling change.

## Adapt only the output layer

When the encoder is frozen, the representation of a position stays the same through every pass. The optional cache stores it once and discards it after tuning. Only 6,400 output parameters change. Both modes below visit every valid position once per epoch in the same shuffled order.

```sh
dsc-core tune --model ordinary.npz new.py --epochs 3 --no-cache --validation heldout.py -o direct.npz
dsc-core tune --model ordinary.npz new.py --epochs 3 --validation heldout.py -o cached.npz
```

At 24 double-precision features per position, storage is 192 bytes per target. Our 80,445 targets needed 15,445,440 bytes (14.73 MiB). The default 64 MiB limit covers the retained matrix only. Arrays, input data, temporary batches and shuffle indices use extra memory. Set `--max-cache-mib` or use `--no-cache` if the data is too large. The CLI skips caching for one pass. Use `tune_head(..., cache=False)` for the Python equivalent.

## Version 0.2 results at the same validation threshold

The experiment checks a fixed validation file every ten updates between 100 and 180. The table shows median training time to the first check at or below 2.50 nats per predicted byte, excluding validation and checkpoint copying. Every seed reached the target. Each method used the same sample stream within each row.

| Sampling | Reference | Fast gradients only | Fast gradients and adaptive grouping |
| --- | ---: | ---: | ---: |
| Random | 0.537 s | 0.229 s | 0.238 s |
| Shared offsets | 0.668 s | 0.283 s | 0.232 s |

Fast gradients alone saved most of the time. Adaptive grouping removed zero rows on random samples and roughly 27% on shared offsets. Comparing the last two columns isolates grouping. On random samples the extra checks did not help time to target. In each of the ten paired runs, all three methods first reached the threshold at the same checkpoint. The largest absolute difference in validation loss after 180 updates was below 5 × 10⁻¹⁶. Those equalities apply within each sampler.

The [PyTorch experiment](PYTORCH.md) uses a different network and reports elapsed time for fixed steps. The NumPy speed ratios do not carry over to it.

## Version 0.1 results for the original gradient calculation

Wall times are sums of three per-seed medians. Each median uses three runs. Every row compares the same workload with and without reuse. Ratios above 1 mean reuse was faster.

| Workload | Encoder rows saved | Baseline | Reuse | Ratio | Pilot ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four versions, random samples | 5.38% | 1.518 s | 1.892 s | 0.80× | 1.08× |
| Four versions, aligned samples | 27.24% | 1.762 s | 1.255 s | 1.40× | 1.30× |
| Random bytes | 0% | 1.668 s | 1.795 s | 0.93× | 0.98× |
| Frozen encoder, one pass | 0% | 0.874 s | 0.928 s | 0.94× | 1.00× |
| Frozen encoder, three passes | 66.67% | 2.751 s | 2.175 s | 1.26× | 1.13× |

The two trials used the same seeds. They check timing variability and cannot establish general performance. The three-pass cache won on all three seeds in the main trial and one in the pilot. Aligned grouping won on all three seeds in both trials. Random sampling showed inconsistent results. The maximum change in held-out loss within paired runs was 4.45 × 10⁻¹⁶ or less.

Choose a method by timing your own data. The next useful test is elapsed time to the same held-out quality on unrelated projects. No large-model, GPU or distributed training result follows from these CPU measurements.

[Raw data and exact settings](../benchmarks/README.md) · [Back to applications](APPLICATIONS.md)
