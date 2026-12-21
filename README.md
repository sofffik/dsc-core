# DSC Core 0.2.0

**Dynamic Structural Compression for repeated text and code.** Edit one line near the start of a file. A simple cache forgets everything after that line. DSC Core can recognize an unchanged passage further down, even if it moved, and reuse earlier predictions there.

This standalone Python project includes a small neural network, a command-line interface, an editor example, a Git adapter and two training experiments. The default package runs locally on CPU with NumPy. An optional three-layer PyTorch Transformer supports CPU and CUDA devices. MLCodec is only needed as an optional source of historical benchmark data.

**Current scope.** The model predicts the next byte from 16 previous bytes. It can measure how surprising the text is to that model. It cannot tell you whether a patch is correct, write code or assess a document's meaning. The measured savings apply to this local model. A model that reads the entire file may depend on every earlier edit.

[Applications](docs/APPLICATIONS.md) · [Training guide](docs/TRAINING.md) · [PyTorch and CUDA](docs/PYTORCH.md) · [Measurements and reproduction](benchmarks/README.md) · [VS Code](examples/vscode/README.md) · [GitHub Actions](examples/GITHUB.md)

## Ready to run

[English PDF guide](docs/DSC-Core-0.2-Guide.pdf) · [Installable wheel and both trained models](release/README.md) · [GPU notebook](examples/DSC-Core-GPU.ipynb)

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

For the optional 1,434,304-parameter PyTorch model, grouping repeated inputs reduced median time for 36 training steps from 5.024 to 3.353 seconds on CPU with shared-offset sampling. On randomly sampled batches the number of saved rows was only 0.12%. CUDA execution and GPU memory use remain unverified.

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
