# A local Transformer in PyTorch

The optional model has 1,434,304 parameters, three causal attention layers, six heads per layer and width 192. It reads independent 16-byte windows. Positions restart inside each window and dropout is disabled. Changes outside a window cannot influence its prediction, even with three layers.

A model with full-document attention, recurrent state, external context, absolute document positions or stochastic layers would require a different reuse rule. The supplied checkpoints and scorer are specific to this architecture.

## Run the model

Use Python 3.10+ and an environment with PyTorch 2.2+ suitable for your machine. From the source root, install the extra and run the following commands. The two input files for comparison are your own text revisions.

```sh
python -m pip install ".[torch]"
python -m dsc_core.torch_backend --device cpu train dsc_core/model.py dsc_core/scoring.py dsc_core/review.py dsc_core/training.py --steps 120 --seed 42 --method fast-auto -o transformer.npz
python -m dsc_core.torch_backend --device cpu compare before.py after.py --model transformer.npz --fast
```

Use `--device cuda` before the subcommand to require a GPU. An unavailable CUDA runtime causes an explicit failure. The default `auto` device chooses CUDA when available. PyTorch checkpoints use a different array layout from the small NumPy model. Both formats are NPZ files. Load trusted files only.

```python
from dsc_core.torch_backend import load_transformer, TorchScorer

session = TorchScorer(load_transformer("transformer.npz", device="cpu"), last_only=True)
session.score(b"Change the first sentence. Keep the second sentence.")
result = session.score(b"Edit the first sentence. Keep the second sentence.", "auto")
print(result.strategy, result.reused, result.computed)
```

Each session copies the model in evaluation mode. Create a fresh session after training. The comparison command checks the reused predictions against a full calculation and returns a nonzero status if any prediction differs or any absolute loss difference exceeds 0.0001. Floating-point results can vary across devices and batch shapes.

## Which training method should I use?

The PyTorch training CLI still defaults to `fast-auto`. Version 0.2.2 adds two opt-in methods, `adaptive` and `direct`. The Python function `fit` keeps its original default, so pass `method="fast-auto"` explicitly there. The device option `--device auto` selects hardware independently of the training method.

| Method | Final block | Repeated windows | When to try it |
| --- | --- | --- | --- |
| `adaptive` | Split final query | Automatic with a quick check | A mix of varied and repetitive batches |
| `direct` | Split final query | Separate | Measure the cost or benefit of grouping |
| `fast-auto` | Final query | Automatic | Related versions, repeated passages, unknown data |
| `fast` | Final query | Separate | Mostly unique data, to skip duplicate detection |
| `auto` | All queries | Automatic | Compare with the previous version |
| `baseline` | All queries | Separate | Full reference run |
| `grouped` | All queries | Always grouped | Check grouping on a small batch |

The baseline encodes each example. Grouping encodes identical input windows once and expands the logits back to the original row order before cross-entropy. All labels keep their weight, including conflicting next bytes. The automatic mode groups when at least 12.5% of rows in a batch of 16 or more could be removed. The check happens on the host and is timed. Every batch uses the current weights.

Only the final position predicts the next byte. In the last block, that position can attend to all 16 keys, including its own. The fast methods keep the joint query, key and value projection, then use only the last query for attention, output projection and feed-forward work. The first two blocks still process all positions with causal masks. For scoring, `--fast` checks this shortcut against the original full calculation using the same checkpoint.

Both fast methods prepare up to 32 minibatches together. CUDA receives one packed transfer per chunk from pinned host memory. Each minibatch still gets its own backward pass and optimizer update. CUDA float32 training uses fused AdamW in these two modes. No hidden state or gradient is reused after a weight update.

## Low repetition in 0.2.2

For `adaptive` and `direct`, the last block projects a query only for the last position. It computes keys and values at every position. Both use fused AdamW for float32 on CUDA and on CPU builds that pass a small kernel check. Other CPU builds fall back to the default optimizer. Both methods use the original checkpoint layout.

On random batches, `adaptive` combines the first and last four bytes of each input into a short tag. Equal windows must have equal tags. When more than seven eighths of tags are distinct, the batch cannot meet the grouping threshold. DSC immediately uses the original rows. Otherwise it compares all 16 bytes before grouping. Even a collision on every tag cannot merge distinct rows. Shared-offset sampling goes straight to the full check. Each minibatch makes a fresh decision.

```sh
python -m dsc_core.torch_backend --device cpu train dsc_core/model.py dsc_core/scoring.py --steps 120 --method adaptive -o adaptive.npz
```

[See the paired comparisons](../benchmarks/CONTROLS.md) or [run all eight methods in Colab](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Controls.ipynb).

## CPU comparison in 0.2.1

The [four-method trial](../benchmarks/speed-cpu.json) used four pinned versions of `src_c/fdl4.c`, 36 AdamW steps, batch size 64, one CPU thread and four seeds. Each time is the median of four runs. The final column counts seeds where `fast-auto` beat `auto`.

| Sampling | Baseline | Auto | Fast | Fast-auto | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 5.204 s | 5.184 s | 4.115 s | 4.201 s | 4/4 |
| Shared offsets | 5.199 s | 3.711 s | 4.095 s | 2.956 s | 4/4 |

With random sampling, grouping saved only 0.09% of rows and `fast` had the lowest median time. With shared offsets, grouping saved 25.73% of rows and `fast-auto` had the lowest median time. The largest difference in mean validation loss against the baseline was below 0.000000046 nats per byte on 512 targets from a separate file. This short test checks numerical agreement. It cannot predict the time needed to train a larger model to convergence.

### Earlier controls in 0.2.0

Three paired seeds used AdamW with a batch size of 64, learning rate 0.0003 and four revisions of one C file. Each time is the median of the three runs. The initial weights and samples match within a pair. The short and longer trials reuse the same seeds.

| Sampling | Steps | Baseline | Auto | Rows saved | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 12 | 2.003 s | 2.010 s | 0.00% | 1.00× |
| Shared offsets | 12 | 2.050 s | 1.260 s | 26.39% | 1.63× |
| Random | 36 | 5.345 s | 4.967 s | 0.12% | 1.08× |
| Shared offsets | 36 | 5.024 s | 3.353 s | 26.07% | 1.50× |

The 36-step aligned run won for all three seeds. Random batches had almost no duplicate inputs, so timing differences there are inconclusive. Aligned sampling drops the parts beyond the shortest file and changes training exposure. Compare methods within one sampling scheme. Neither trial measures time to convergence. The 512 positions from the beginning of a separate file check numerical drift only. The maximum difference in mean loss between paired runs was below 0.000000051 nats per byte.

### Separate prediction test

The release Transformer trained for 120 steps using `--method auto` on the four Python files listed in the command above. A separate full C file, `src_c/fdli.c`, provided 30,701 held-out targets. The Transformer got 31.61% correct and 3.335 nats per byte. A last-byte table fit on the same sources got 31.05% and 3.491 nats per byte with add-one smoothing. This small difference on one file tells us little about other languages or projects.

## Tesla T4 results for 0.2.1

A separate contributed run on a Tesla T4 used PyTorch 2.14.1+cu130, the same four C revisions, 120 updates, six paired seeds and all four 0.2.1 methods. Each cell shows median seconds. Memory shows the maximum allocated tensor memory across seeds. The comparison uses the baseline in the same run. All 144 fits passed the loss check. The largest mean validation loss difference from the baseline was below 0.0000012 nats per byte.

| Positions | Batch | Baseline | Auto | Fast | Fast-auto | Time saved vs baseline | Peak MiB, baseline → fast-auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 64 | 0.747 | 0.712 | 0.725 | 0.636 | 14.9% | 75.5 → 70.8 |
| Random | 256 | 2.283 | 2.289 | 1.845 | 1.847 | 19.1% | 199.2 → 181.4 |
| Random | 1024 | 8.480 | 8.490 | 7.114 | 7.111 | 16.1% | 688.6 → 619.6 |
| Shared offsets | 64 | 0.721 | 0.761 | 0.660 | 0.654 | 9.3% | 75.5 → 70.7 |
| Shared offsets | 256 | 2.251 | 1.657 | 1.813 | 1.322 | 41.3% | 199.2 → 157.0 |
| Shared offsets | 1024 | 8.456 | 6.092 | 7.061 | 4.923 | 41.8% | 688.6 → 486.0 |

At batch sizes 256 and 1024, `fast-auto` beat the baseline for all six seeds with both samplers. Random batches skipped zero rows at those sizes and `fast` finished within 0.1% of `fast-auto` by median time. The optimized execution path accounts for the improvement there. With shared offsets, grouping cut a further 27.1% and 30.3% from the `fast` times. At batch size 64 the timing differences were less consistent. These are fixed-step results for one model. The subsequent 0.2.2 methods were absent from this run.

## Tesla T4 results for 0.2.0

A contributed run used PyTorch 2.14.1+cu130, a Tesla T4, the same four C revisions and six seeds (71–76) per sampler and batch size. The table summarizes the reported trials. Each time is the median for 120 training steps. Each memory figure is the maximum peak PyTorch allocation across the six trials. Wins count matching seeds where `auto` took less time than `baseline`.

| Sampling | Batch | Baseline | Auto | Wins | Rows saved | Peak MiB, baseline → auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 64 | 0.741 s | 0.759 s | 1/6 | 0.22% | 76.6 → 76.6 |
| Random | 256 | 2.109 s | 2.096 s | 4/6 | 0.00% | 199.6 → 199.6 |
| Random | 1024 | 8.358 s | 8.332 s | 2/6 | 0.00% | 688.2 → 688.2 |
| Shared offsets | 64 | 0.805 s | 0.798 s | 4/6 | 26.11% | 76.6 → 76.6 |
| Shared offsets | 256 | 2.171 s | 1.622 s | 6/6 | 27.22% | 199.6 → 172.5 |
| Shared offsets | 1024 | 8.340 s | 6.073 s | 6/6 | 28.23% | 688.2 → 542.9 |

With shared offsets, elapsed time fell by 25.3% at batch size 256 and 27.2% at 1024. With 64 examples, the number of repeated inputs alone was a poor predictor of elapsed time. Small batches can leave little arithmetic to save relative to fixed costs. Random positions rarely repeated. The largest difference in mean validation loss across the 36 pairs was below 0.000000042 nats per byte. The six edit checks reported zero top-1 differences.

Use shared offsets only if it makes sense to sample matching positions from related revisions. It changes the examples seen during training. A larger batch also processes more examples per step. Compare each row with its own control. This experiment predates `fast` and `fast-auto`.

## Memory and GPU testing

Weights use 5,737,216 bytes in float32. The longer CPU trial's process peaked at 400.35 MiB including interpreter, PyTorch, copies, training and validation. This is a high-water mark over the whole process. It cannot establish memory savings between methods.

The new 0.2.2 methods have only been measured on CPU so far. The CUDA benchmark synchronizes at both timing boundaries and resets peak allocation statistics before each fit. It reports peak allocated tensor bytes including the model and optimizer. It excludes unused reserved blocks, other applications and validation. A CPU report has null CUDA fields.

```sh
python -m unittest discover -s tests -v
python benchmarks/speed.py --device cuda --steps 36 --repeats 4 > gpu-demo.json
for batch in 64 256 1024; do
  python benchmarks/speed.py --device cuda --steps 120 --repeats 6 --batch-size "$batch" --repo ../mlcodec-history > "gpu-history-$batch.json"
done
```

Without a repository the script creates four deliberately similar Python inputs. Use the history option to compare against the published CPU experiment.

[Reproduce the 0.2.1 methods in Colab](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Speed.ipynb). Select a GPU runtime and run all cells. The defaults match the T4 history test above. For a quick test, use `HISTORY_BATCHES = [256]`. For the generated demo alone set `RUN_ORIGINAL_DEMO = True` and `HISTORY_BATCHES = []`. The notebook checks file hashes and saves `dsc-speed-results.json` with individual runs and errors. Look for `verified`, compare `fast-auto_vs_auto` for the upgrade, and compare `fast-auto_vs_fast` for grouping. The [archived notebook](../examples/DSC-Core-GPU.ipynb) only tests the older methods.
