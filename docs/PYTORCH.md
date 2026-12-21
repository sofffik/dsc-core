# A local Transformer in PyTorch

The optional model has 1,434,304 parameters, three causal attention layers, six heads per layer and width 192. It reads independent 16-byte windows. Positions restart inside each window and dropout is disabled. Changes outside a window cannot influence its prediction, even with three layers.

A model with full-document attention, recurrent state, external context, absolute document positions or stochastic layers would require a different reuse rule. The supplied checkpoints and scorer are specific to this architecture.

## Run the model

Use Python 3.10+ and an environment with PyTorch 2.2+ suitable for your machine. From the source root, install the extra and run the following commands. The two input files for comparison are your own text revisions.

```sh
python -m pip install ".[torch]"
python -m dsc_core.torch_backend --device cpu train dsc_core/model.py dsc_core/scoring.py dsc_core/review.py dsc_core/training.py --steps 120 --seed 42 --method auto -o transformer.npz
python -m dsc_core.torch_backend --device cpu compare before.py after.py --model transformer.npz
```

Use `--device cuda` before the subcommand to require a GPU. An unavailable CUDA runtime causes an explicit failure. The default `auto` device chooses CUDA when available. PyTorch checkpoints use a different array layout from the small NumPy model. Both formats are NPZ files. Load trusted files only.

```python
from dsc_core.torch_backend import load_transformer, TorchScorer

session = TorchScorer(load_transformer("transformer.npz", device="cpu"))
session.score(b"Change the first sentence. Keep the second sentence.")
result = session.score(b"Edit the first sentence. Keep the second sentence.", "auto")
print(result.strategy, result.reused, result.computed)
```

Each session copies the model in evaluation mode. Create a fresh session after training. The comparison command checks the reused predictions against a full calculation and returns a nonzero status if any prediction differs or any absolute loss difference exceeds 0.0001. Floating-point results can vary across devices and batch shapes.

## Training and CPU results

The baseline encodes each example. Grouping encodes identical input windows once and expands the logits back to the original row order before cross-entropy. All labels keep their weight, including conflicting next bytes. The automatic mode groups when at least 12.5% of rows in a batch of 16 or more could be removed. The check happens on the host and is timed. Every batch uses the current weights.

Three paired seeds used AdamW with a batch size of 64, learning rate 0.0003 and four revisions of one C file. Each time is the median of the three runs. The initial weights and samples match within a pair. The short and longer trials reuse the same seeds.

| Sampling | Steps | Baseline | Auto | Rows saved | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 12 | 2.003 s | 2.010 s | 0.00% | 1.00× |
| Shared offsets | 12 | 2.050 s | 1.260 s | 26.39% | 1.63× |
| Random | 36 | 5.345 s | 4.967 s | 0.12% | 1.08× |
| Shared offsets | 36 | 5.024 s | 3.353 s | 26.07% | 1.50× |

The 36-step aligned run won for all three seeds. Random batches had almost no duplicate inputs, so timing differences there are inconclusive. Aligned sampling drops the parts beyond the shortest file and changes training exposure. Compare methods within one sampling scheme. Neither trial measures time to convergence. The 512 positions from the beginning of a separate file check numerical drift only. The maximum difference in mean loss between paired runs was below 0.000000051 nats per byte.

### Separate prediction test

The release Transformer trained for 120 steps on four Python files listed in the command above. A separate full C file, `src_c/fdli.c`, provided 30,701 held-out targets. The Transformer got 31.61% correct and 3.335 nats per byte. A last-byte table fit on the same sources got 31.05% and 3.491 nats per byte with add-one smoothing. This small difference on one file tells us little about other languages or projects.

### Memory and GPU status

Weights use 5,737,216 bytes in float32. The longer CPU trial's process peaked at 400.35 MiB including interpreter, PyTorch, copies, training and validation. This is a high-water mark over the whole process. It cannot establish memory savings between methods.

No GPU was available for these results. The CUDA benchmark synchronizes at both timing boundaries and resets peak allocation statistics before each fit. It reports peak allocated tensor bytes including the model and optimizer. It excludes unused reserved blocks, other applications and validation. A CPU report has null CUDA fields.

```sh
python -m unittest discover -s tests -p test_transformer.py -v
python benchmarks/transformer.py --device cuda --steps 36 > gpu-demo.json
python benchmarks/transformer.py --device cuda --steps 36 --repo ../mlcodec-history > gpu-history.json
```

Without a repository the script creates four deliberately similar Python inputs. Use the history option to compare against the published CPU experiment. The release includes a self-contained Jupyter notebook for a CUDA runtime. Its default uses the constructed inputs. Set `USE_HISTORY = True` for the public history trial.
