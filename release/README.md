# DSC Core 0.9.0 • Quick start

This folder contains a ready-to-install wheel, two trained demonstration checkpoints and two versions of a Python example. The two files differ by a single word in a string. The comparison reads the files as text.

Use a Python 3.10+ virtual environment. Run these commands from the **project root**. First compare the release files with [SHA256SUMS](SHA256SUMS). Install only a wheel that you trust.

```sh
sha256sum -c release/SHA256SUMS
python -m pip install release/dsc_core-0.9.0-py3-none-any.whl
dsc-core compare release/before.py release/after.py --model release/example.npz
dsc-core demo
```

Expect 886 reused scores and 24 recomputed scores for the example edit. With PyTorch installed, check the three-layer model in the same way.

```sh
python -m dsc_core.torch_backend --device cpu compare release/before.py release/after.py --model release/transformer.npz --fast
```

Both existing 0.2.0 checkpoints work with 0.9.0. They trained on the same four source files with LF endings. The NumPy checkpoint uses 1,200 steps with batch size 256. The Transformer uses 120 steps with batch size 64. Both use seed 42. To train fresh models, pick new paths.

```sh
dsc-core train dsc_core/model.py dsc_core/scoring.py dsc_core/review.py dsc_core/training.py --steps 1200 --seed 42 --method fast -o new-example.npz
python -m dsc_core.torch_backend --device cpu train dsc_core/model.py dsc_core/scoring.py dsc_core/review.py dsc_core/training.py --steps 120 --seed 42 --method auto -o new-transformer.npz
```

[Application guide](../docs/DSC-Core-0.2-Guide.pdf) · [Compare eight methods in Colab](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Controls.ipynb) · [Measurements](../benchmarks/README.md) · [Licence](../LICENSE.md)

The Transformer command above reproduces the original method. Use `--method adaptive` for the optional 0.2.2 training path. The 0.2.1 [four-method comparison](../examples/DSC-Core-Speed.ipynb) and 0.2.2 [PyTorch controls](../examples/DSC-Core-Controls.ipynb) require a CUDA runtime. See [results and limits](../benchmarks/CONTROLS.md). Older wheels remain available for comparison.


## Optional GPT-2 experiment

The 0.9.0 wheel includes `dsc_core.causal.causal_loss` and the `python -m dsc_core.tune_gpt2` command for [saving and reloading fine-tuned weights](../docs/GPT2.md#fine-tune-on-local-files-and-save-the-weights). From the project root, install the GPT-2 extra with `python -m pip install "release/dsc_core-0.9.0-py3-none-any.whl[gpt2]"`. The [training example](../docs/GPT2.md) downloads pinned public weights separately. The two small demonstration checkpoints above are unchanged.

For examples with the same beginning and different endings, try [`--method prefix --plan-only`](../docs/GPT2.md#shared-prefixes-on-cpu). It compares the number of positions needed with and without partial sharing. The [CPU comparison](../benchmarks/COMPETITION.md) covers PyTorch, LOMO and Optimi.

Version 0.9.0 includes [automatic update selection and AdamW for GPT-2](../docs/GPT2.md#choose-an-update-and-optimizer). Try `--update auto` with plain SGD or `--optimizer adamw` for standard AdamW. Saved weights can be reloaded with a fresh optimizer. Compare `--update direct` and `--update in-backward` on the same files and starting weights. Both report throughput and peak memory. The default remains ordinary SGD. Try `--private-weights` on short CPU runs if enough RAM is available for a temporary copy.

Use the [CPU preview](../docs/GPT2.md#preview-batch-order-on-cpu) to check for repeated inputs before downloading weights. Switch on `--batching auto` to try a different batch order. The default keeps the original order.

[Run both experiments on one GPU](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Both.ipynb)
