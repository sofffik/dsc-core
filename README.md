# DSC Core 0.6.0

**Dynamic Structural Compression for repeated text and code.** Edit one line near the start of a file. A simple cache forgets everything after that line. DSC Core can recognize an unchanged passage further down, even if it moved, and reuse earlier predictions there.

This standalone Python project includes a small neural network, a command-line interface, an editor example, a Git adapter and training experiments. The default package runs locally on CPU with NumPy. An optional three-layer PyTorch Transformer supports CPU and CUDA devices. MLCodec is only needed as an optional source of historical benchmark data.

**Current scope.** The small local model predicts the next byte from 16 previous bytes. It can measure how surprising the text is to that model. It cannot tell you whether a patch is correct, write code or assess a document's meaning. The edit timings apply to this local model. A model that reads the entire file may depend on every earlier edit.

[Applications](docs/APPLICATIONS.md) · [Training guide](docs/TRAINING.md) · [PyTorch and CUDA](docs/PYTORCH.md) · [Measurements and reproduction](benchmarks/README.md) · [VS Code](examples/vscode/README.md) · [GitHub Actions](examples/GITHUB.md)

## Fine-tune GPT-2 on your own files

**New in 0.6.0.** [Measure training speed and memory](docs/GPT2.md#measure-speed-and-peak-memory) on CPU or CUDA. The optional `--update in-backward` mode applies plain SGD one parameter at a time as gradients become available. It keeps the order of your examples. Ordinary SGD remains the default.

[Preview your files on CPU](docs/GPT2.md#preview-batch-order-on-cpu) to see whether grouping nearby examples would reduce repeated work. The preview needs only the GPT-2 tokenizer. The training command downloads the remaining public checkpoint files (about 523 MiB) and saves your updated model and tokenizer to a new directory.

```sh
python -m pip install ".[gpt2]"
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --max-steps 2 --plan-only
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --max-steps 2 -o ../tuned-gpt2
```

Replace the examples with related versions of your own UTF-8 files. If `suggested_batching` is `auto`, try adding `--batching auto` to the training command. It can move examples between nearby updates, so check quality on separate data. The default preserves update order. Training runs locally.

### What the tests found

In a [matched four-thread CPU pilot](docs/GPT2.md#speed-results-in-060) with the 124-million-parameter GPT-2 model, both DSC versions used automatic batching. Version 0.6.0 used the optional in-backward updates. Training examples, their order and the starting model were identical in each comparison.

| Files | 0.5.0 training | 0.6.0 training | 0.6.0 throughput | Peak process memory, old → new |
| --- | ---: | ---: | ---: | ---: |
| C revisions, eight steps | 6.604 s | **5.977 s** | 171 tokens/s | 1,872 → 1,618 MiB |
| Different Python files, four steps | **5.001 s** | 5.103 s | 100 tokens/s | 1,876 → 1,655 MiB |

On the C revisions, median training time fell by 9.5% and peak memory by 13.6%. On unique inputs the process used 11.8% less peak memory and median training time rose by 2.0%. On unique inputs, [two warm runs](docs/GPT2.md#warm-model-control-on-unique-inputs) disagreed on which was faster, plain PyTorch or 0.6.0. The clearest benefit there was lower memory use. These short runs do not establish final quality or GPU performance. [See raw measurements](benchmarks/gpt-speed-cpu.json) and [how to repeat them](benchmarks/README.md#version-060-speed-memory-and-time-to-target).

Earlier experiments tested [batch order](docs/GPT2.md#batch-order-results), [time to a validation target](docs/GPT2.md#time-to-a-validation-target) and [input sharing within a batch](docs/GPT2.md#paired-cpu-experiment-in-030). They used different settings. Their percentage savings do not add together.

[Run the 0.2.2 controls and GPT-2 in one Colab notebook](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Both.ipynb). The two GitHub workflows can run in parallel on separate CPU runners. In Colab, the experiments take turns on one GPU to keep timings independent.

## Ready to run

[English PDF guide](docs/DSC-Core-0.2-Guide.pdf) · [Installable wheel and both trained models](release/README.md) · [Compare eight training methods in Colab](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Controls.ipynb)

Run the two included checkpoints on an example edit without training. The [release instructions](release/README.md) include file verification and the training commands.

## Try a one-byte edit

From the project directory, use Python 3.10 or later in a virtual environment.

```sh
python -m pip install .
dsc-core demo
python examples/document.py
```

The demo trains a small model on generated code and changes one number. In this example the revised file has 3,465 positions to score. DSC reuses 3,448 and computes 17. Look for `"verified": true` in the JSON. This means every prediction matched a full pass and each loss differed by at most 1e-12. The document example changes “Monday” to “Thursday”.

## Use your own files

```sh
dsc-core train dsc_core/model.py dsc_core/scoring.py -o example.npz
dsc-core compare before.py after.py --model example.npz
dsc-core review --repo /path/to/repo --base HEAD~1 --head HEAD --model example.npz --cache-dir "$HOME/.cache/dsc-core"
dsc-core tune --model example.npz notes.txt --epochs 3 -o tuned.npz
```

Replace sample paths with your files. The optional disk cache stores derived scores. Keep it in a private, trusted directory outside the repository. Each checkpoint needs a new output path. Load only trusted checkpoints. The equivalent entry point is `python -m dsc_core`. The CLI reports JSON. For an interactive application, keep one scorer per open document.

```python
from dsc_core import Scorer, load_model

session = Scorer(load_model("example.npz"))
session.score(b"The first draft will be available on Monday.")
edit = session.score(b"The revised draft will be available on Monday.")
print(edit.reused, edit.computed, edit.mean_loss)
session.clear()
```

## Where the time went

Across 45 changes to six real source files, automatic reuse kept 79.87% of byte scores and matched all 1,955,834 predictions from full rescoring. Times sum the median for each change. The second row includes one original pass per pair.

| CPU time | Full | Prefix | Both ends | Search all regions | Automatic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edited versions | 7.519 s | 5.486 s | 3.464 s | 1.608 s | 1.630 s |
| Both versions | 14.832 s | 12.798 s | 10.777 s | 8.921 s | 8.943 s |

A separate local Git trial compared three successive MLCodec commits. Reviewing the next change took 0.483 s after the previous comparison had populated the disk cache, versus 2.039 s with caching disabled. Repeating the identical comparison took 0.221 s. This one case involved eight eligible files. It is a local command timing, including process startup.

## Training changes

The optimized NumPy backward pass reached a validation threshold of 2.50 nats per byte in 0.229 s versus 0.537 s for the reference implementation. Both used the same random batches. These are medians over five seeds on a small model. The speedup here comes from accumulating gradients more efficiently.

The optional PyTorch model predicts one byte at a time. Its final layer now finishes only the position used for that prediction. Earlier layers still process the entire 16-byte window. During training the new `fast-auto` method also prepares multiple batches together and shares work between repeated examples within each batch.

On four real revisions of a C file, **36 steps took 19–20% less CPU time** than the previous `auto` method. Times are medians over four matched seeds. Each method saw the same examples in the same order within each row.

| Training examples | Previous `auto` | New `fast-auto` | Time saved |
| --- | ---: | ---: | ---: |
| Random byte positions | 5.184 s | 4.201 s | 19.0% |
| Same offset across versions | 3.711 s | 2.956 s | 20.4% |

These short runs measure time per fixed amount of training. They do not establish how quickly the model reaches a given quality. [Raw CPU measurements](benchmarks/speed-cpu.json) include the original baseline and a version without duplicate detection.

**When does grouping help on a GPU?** In a reported [Tesla T4 comparison with 0.2.1](docs/PYTORCH.md#tesla-t4-results-for-021), `fast-auto` cut time by 41–42% versus the full baseline with shared offsets and batches of 256 or 1024. Compared with the same fast path without grouping, the savings were 27–30%. On random positions at those sizes, the faster execution path saved 16–19% against the baseline and grouping skipped zero rows.

**What if few examples repeat?** Version 0.2.2 adds optional `--method adaptive` and `--method direct` to the PyTorch trainer. Both avoid projecting unused queries in the final block. Adaptive can rule out batches below the grouping threshold without sorting full windows. [Eight training methods](benchmarks/CONTROLS.md) compare the changes against a separate PyTorch implementation, including an optimized final-query control. The 0.2.2 results are CPU measurements. On random C data, adaptive took 1.9% less time than fast-auto and 5.6% more than the optimized PyTorch final-query control. With shared offsets, adaptive took 27.8% less time than that control and 2.3% less than PyTorch with exact grouping. The last comparison was close, with 5 wins in 8 pairs. [Run the GPU comparison](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Controls.ipynb) to test your own device.

See [how to choose a method](docs/TRAINING.md) and [the paired CPU trials](benchmarks/README.md) for other cases, quality checks and limits.

## Check the project

```sh
python -m unittest discover -s tests -v
python benchmarks/summary.py
```

The first command tests the Python package. PyTorch and CUDA tests skip when their respective runtimes are absent. The second reads the recorded CSV files. [Full reproduction](benchmarks/README.md) runs the measurements again.

## Origin and terms

Adapted from Sofia Budman's [MLCodec DSC research](https://github.com/sofffik/mlcodec/tree/3224b0b5be27c4b7014838432a7b7e7d6deb6322). This extraction focuses on local prediction reuse and training. Other DSC research directions remain separate.

Copyright © 2026 Sofia Budman. See [LICENSE.md](LICENSE.md) for PolyForm Noncommercial 1.0.0 and [COMMERCIAL.md](COMMERCIAL.md) for the author's commercial licensing notice.
