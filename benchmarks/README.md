# How to reproduce the measurements

The package works on its own. Only the experiments below use public MLCodec history. From the DSC Core source root, run the following in a POSIX shell. The first command reads saved measurements and needs no external data.

```sh
python benchmarks/summary.py
git clone --branch dev https://github.com/sofffik/mlcodec.git ../mlcodec-history
python benchmarks/reuse.py --repo ../mlcodec-history > new-reuse.csv
python benchmarks/quality.py --repo ../mlcodec-history > new-quality.csv
python benchmarks/cache.py > local-cache-demo.json
```

Use a full clone. [history.json](history.json) pins 51 blobs across six paths by commit and verifies each SHA-256 digest. The recorded runs used identical verified snapshots via `--snapshots`. To use that option, put each path's raw blobs in `<directory>/<source path>/00.bin`, `01.bin` and so on, newest first. A mismatch stops the run. No data files from the external repository are bundled.

The measurements used Linux on an AMD EPYC 9V74 CPU, Python 3.12.16, NumPy 2.3.5 and OpenBLAS 0.3.30. Timing scripts set BLAS and OpenMP thread counts to one. Elapsed time varies with host load. The project does not require a GPU.

## Version 0.9.0 shared prefixes and CPU optimizers

The [comparison and reproduction guide](COMPETITION.md) covers two input patterns, an optimizer comparison with OpenLMLab LOMO and Optimi, and a full-epoch scan of the same 51 verified snapshots. Check the recorded training results with `python benchmarks/check_compete.py benchmarks/gpt-compete-cpu.json`. This check only needs Python.

## Version 0.8.1 input lengths

Read the [recorded context measurements](gpt-context-cpu.json) using the first command. The rest repeat the run on Linux with the GPT-2 extra installed and a verified checkpoint in `../gpt2-local`. The next section includes the installation and download commands.

```sh
python benchmarks/gpt_context.py --check benchmarks/gpt-context-cpu.json
python benchmarks/gpt_context.py --model-dir ../gpt2-local > contexts.json
python benchmarks/gpt_context.py --check contexts.json
```

Each pair compares manually selected updates on the same four steps. The checker compares target counts, encoded rows and mean loss. Timing order alternates between lengths. [See how the automatic choice uses matrix sizes](../docs/GPT2.md#input-length-and-memory).

## Version 0.8.0 training for 100 steps

Check the [saved Linux CPU report](gpt-long-cpu.json) with just Python. The checker verifies the training protocol, the shared input digest, the ordered checkpoints, the per-step SGD losses and the held-out losses. It computes the first measured target hit and includes the time spent on all validation checks through that hit.

```sh
python benchmarks/check_gpt_long.py benchmarks/gpt-long-cpu.json
python benchmarks/plot_gpt_long.py > long.svg
```

To repeat the measurement, start in the source checkout on Linux. The benchmark downloads the pinned public GPT-2 model if needed. Its input files are part of this project. No MLCodec checkout or GPU is needed.

```sh
python -m pip install ".[gpt2]"
python benchmarks/gpt_long.py --model-dir ../gpt2-local --download > long.json
python benchmarks/check_gpt_long.py long.json
```

For a quick pipeline check, pass `--smoke` to both commands that handle the report. This runs four steps per method. The full checker rejects these shorter measurements. On GitHub, [Pretrained GPT-2](https://github.com/sofffik/dsc-core/actions/workflows/gpt2.yml) checks the saved measurements and runs the short version on relevant pushes. Choose **Run workflow** and enable **long_run** to repeat the full CPU benchmark.

The protocol runs each method in its own process, sequentially. It uses the same 800 distinct 16-token inputs in the same order, then checks a separate 512-target file after the final step. The three SGD paths should agree numerically. AdamW has its own learning dynamics. See [how to interpret the results](../docs/GPT2.md#training-for-100-steps).

## Version 0.7.0 direct CPU updates

The [warm comparison](gpt-direct-warm-cpu.json) uses six rotations of three methods on unique Python inputs. The [fresh-process comparison](gpt-direct-cpu.json) includes the first update, reports peak process memory and checks time to a fixed validation target on two workloads. A [second fresh-process experiment](gpt-direct-private-cpu.json) charges each method for copying its weights before training. [Read the protocol and limits](../docs/GPT2.md#direct-matrix-updates-on-cpu). The following commands need only Python.

```sh
python benchmarks/gpt_steady.py --check benchmarks/gpt-direct-warm-cpu.json
python benchmarks/check_gpt_speed.py benchmarks/gpt-direct-cpu.json
python benchmarks/check_gpt_speed.py benchmarks/gpt-direct-private-cpu.json
```

To repeat the experiments, use the Git checkout including the previous wheel under `release/`. The scripts verify its SHA-256 digest before loading 0.6.0. The fresh processes use the pinned history described above. The first command downloads the verified GPT-2 checkpoint if needed. The warm test needs only the checkpoint and the included Python sources.

```sh
python -m pip install ".[gpt2]"
python benchmarks/gpt_speed.py --control direct --model-dir ../gpt2-local --download --repo ../mlcodec-history --threads 4 > direct.json
python benchmarks/check_gpt_speed.py direct.json
python benchmarks/gpt_speed.py --control direct --private-weights --model-dir ../gpt2-local --repo ../mlcodec-history --threads 4 > private.json
python benchmarks/check_gpt_speed.py private.json
python benchmarks/gpt_steady.py --control direct --model-dir ../gpt2-local --threads 4 > warm.json
python benchmarks/gpt_steady.py --check warm.json
```

The GPT-2 workflow repeats the warm comparison on a GitHub CPU runner. It checks loss agreement and reports timing without enforcing a speed threshold. Compare methods within a run because host hardware and load vary.

## Version 0.6.0 speed, memory and time to target

The [speed comparison](gpt-speed-cpu.json) measures GPT-2 in separate processes. A [second experiment](gpt-steady-cpu.json) uses only unique inputs in one Python process, with a training warm-up. Recompute the recorded summaries using only Python.

```sh
python benchmarks/check_gpt_speed.py benchmarks/gpt-speed-cpu.json
python benchmarks/gpt_steady.py --check benchmarks/gpt-steady-cpu.json
python benchmarks/gpt_steady.py --check benchmarks/gpt-sparse-cpu.json
```

To rerun the comparison, use the source checkout with the previous wheel under `release/` and the public MLCodec history described above. Both experiments verify the SHA-256 digest of the released 0.5.0 wheel before running its code. Run one experiment at a time.

```sh
python -m pip install ".[gpt2]"
python benchmarks/gpt_speed.py --model-dir ../gpt2-local --download --repo ../mlcodec-history --threads 4 > speed.json
python benchmarks/check_gpt_speed.py speed.json
python benchmarks/gpt_steady.py --model-dir ../gpt2-local --threads 4 > steady.json
python benchmarks/gpt_steady.py --check steady.json
python benchmarks/gpt_steady.py --control sparse --model-dir ../gpt2-local --threads 4 > sparse.json
python benchmarks/gpt_steady.py --check sparse.json
```

The [sparse embedding experiment](gpt-sparse-cpu.json) repeats the warm model control with a sparse gradient on the input embedding in place of the 0.5.0 reference. The output layer still computes full vocabulary scores.

Use `--device cuda` on the first training command to repeat that comparison on a GPU. The second experiment uses the CPU. [Read the protocol and limits](../docs/GPT2.md#speed-results-in-060) before interpreting timings.

## Version 0.5.0 batch order on CPU

[Full-epoch counts](gpt-scan-cpu.json) and [paired training measurements](gpt-order-cpu.json) answer different questions. See the [method and limitations](../docs/GPT2.md#batch-order-results). The first command below needs only Python. To repeat the experiments, install the GPT-2 extra and use the pinned history above. The scan only needs the tokenizer and can run first.

```sh
python benchmarks/check_order.py benchmarks/gpt-order-cpu.json benchmarks/gpt-scan-cpu.json
python -m pip install ".[gpt2]"
python -m dsc_core.tune_gpt2 release/before.py --model-dir ../gpt2-local --plan-only --download
python benchmarks/gpt_scan.py --model-dir ../gpt2-local --repo ../mlcodec-history > scan.json
python benchmarks/gpt_order.py --model-dir ../gpt2-local --download --repo ../mlcodec-history > order.json
python benchmarks/check_order.py order.json scan.json
```

The checks validate sample counts, the paired schedule and finite results. A changed SGD order can change loss. The checker reports those differences and requires matching CPU results when order stays fixed. Timing does not determine test success.

## Version 0.4.0 time to a fixed validation target

Use the [GPT-2 protocol](../docs/GPT2.md) to compare a fixed improvement in validation loss. [Raw measurements](target-cpu.json) include the loss trajectory with and without grouping, elapsed time including validation, training-only time and a separate test file. Run `python benchmarks/check_target.py benchmarks/target-cpu.json` to recompute the report without a model download.

## Version 0.3.0 pretrained GPT-2

[Training protocol and limits](../docs/GPT2.md) · [Raw CPU measurements](gpt2-cpu.json) · [Summary checker](check_gpt2.py). Recompute the table with `python benchmarks/check_gpt2.py benchmarks/gpt2-cpu.json`. The checker uses only the standard library. The [combined GPU notebook](../examples/DSC-Core-Both.ipynb) runs both the earlier controls and the new language model. Regenerate it with `python tools/build_combined_notebook.py`.

## Version 0.2.2 training controls

[Compare eight methods and test rare repeats](CONTROLS.md) on real C revisions, uniform bytes and matching offsets. The comparison includes a separate PyTorch model, three AdamW implementations and a grouping control using `torch.unique`. The [0.2.1 T4 results](../docs/PYTORCH.md#tesla-t4-results-for-021) apply to the four older methods only.

## Version 0.2.1 training speed

The [public history run](speed-cpu.json) and [constructed Python demo](speed-demo-cpu.json) compare the earlier `baseline` and `auto` methods with `fast` and `fast-auto`. Install the [PyTorch extra](../docs/PYTORCH.md) first. To reproduce the runs use one thread and four seeds.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/speed.py --device cpu --steps 36 --batch-size 64 --repeats 4 --repo ../mlcodec-history > history-run.json
python benchmarks/speed.py --device cpu --steps 36 --batch-size 64 --repeats 4 > demo-run.json
```

The history run uses four revisions of `src_c/fdl4.c` and checks 512 targets from `src_c/fdli.c`. The demo substitutes three different numbers for 256 in copies of `dsc_core/model.py` and checks 512 targets from `dsc_core/scoring.py`. Repetition is deliberately high in the demo. Compare methods within the same dataset, batch size and sampling strategy.

Each group of four seeds balances execution order. Starting weights, samples and update counts match within each seed. Timings include optimizer setup, sampling, duplicate detection when enabled, packing, transfers and updates. They exclude warm-up, file loading, model construction and validation. The reference scorer measures validation loss for all methods. The summary checks finite losses and rejects a comparison if mean loss differs by more than 0.001 nats per byte from the baseline or between the compared methods.

- `ratio` divides the control's median time by the candidate's median time. The documentation uses these median times to calculate percentage savings.
- `median_paired_ratio` takes the median of the per-seed speed ratios. Values above 1 favour the first named method. Check `verified` and the number of wins before interpreting a speed ratio.
- `fast-auto_vs_auto` measures the upgrade. `fast_vs_baseline` measures the new computation and data handling without grouping. `fast-auto_vs_fast` measures the effect of enabling automatic grouping on the new path.

Use `--device cuda` for synchronized GPU timings or [run the Colab notebook](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Speed.ipynb). The notebook includes the source and five snapshot identifiers. Run `python tools/build_speed_notebook.py` from the project root to regenerate it. CI checks that it matches the source and runs a short CPU comparison. CI does not enforce a timing threshold.

## Version 0.2.0 measurements

- [reuse.csv](reuse.csv) compares full, prefix, both ends, interior search and automatic matching on 45 adjacent pairs. All predictions must match and per-target losses must agree to 1e-12. Each method starts with the same original. Three repetitions rotate their order. We sum the per-pair median seconds. The small timing model trained for 200 baseline steps on `model.py` only, batch 256, seed 42. Its 22.10% top-1 accuracy reflects this limited training set. The release checkpoints have separate training recipes.
- [quality.csv](quality.csv) uses the four newest pinned `src_c/fdl4.c` versions and the whole newest `src_c/fdli.c` as validation. Adam runs for 180 steps at 0.01 with 256 examples per step. The seed rotates method order. Five seeds (51 through 55) measure training time to the first validation checkpoint at or below 2.50 nats per byte. Snapshots are taken every ten steps from 100, evaluated after training and excluded from the timer. This threshold was chosen for this dataset. See [training](../docs/TRAINING.md).
- [cache.json](cache.json) measures full local commands including process startup, model loading and Git reads. A checkpoint trains once outside the timer for 50 steps on `model.py`. Four rounds rotate disabled, fresh disk cache, repeated comparison and next commit. The next-commit cache is primed only by the immediately preceding comparison. Its three hits restored base scores. A large generated text file contributed heavily to this example. OS file caches stay enabled. RSS covers the child Python process. Disk bytes sum entry sizes.
- [12 steps](transformer-cpu.json) and [36 steps](transformer-cpu-36.json) report separate PyTorch 2.16.0+cpu tests with matched seeds 71, 72 and 73. Validation checks use 512 byte targets. [transfer.json](transfer.json) compares one separately trained Transformer with a bigram model on all 30,701 targets of a held-out C file. See [PyTorch](../docs/PYTORCH.md) for training instructions and device limits.

Reproduce the three-commit example with the public Git history. For the last four commands install PyTorch and train the checkpoint as shown in the [guide](../docs/PYTORCH.md).

```sh
git -C ../mlcodec-history fetch origin refs/pull/2/head
python benchmarks/cache.py --repo ../mlcodec-history --prior b87535521cd586ccfe86f1e264264eff62a65266 --base 04af0d38cf419e9d14b459e3630a1700256e3fbf --head 3224b0b5be27c4b7014838432a7b7e7d6deb6322 --repeats 4 > new-cache.json
python -m unittest discover -s tests -p test_transformer.py
python benchmarks/transformer.py --repo ../mlcodec-history --steps 12 --device cpu > torch12.json
python benchmarks/transformer.py --repo ../mlcodec-history --steps 36 --device cpu > torch36.json
python benchmarks/transfer.py --repo ../mlcodec-history --model transformer.npz > new-transfer.json
```

## Archived version 0.1 measurements

The following results and commands refer to version 0.1.0. Its training data included source files that changed in version 0.2. Use the original revision `ef738686e190df1939267da16f9cc0739b0eb537` from the bundled Git history to reproduce them.

### Rescoring edits

[edits.csv](edits.csv) covers 45 adjacent pairs. Each original is scored once. The revised file is measured three times per strategy, rotating the order. A warm-up runs on the first pair. Every strategy starts with the same frozen weights and original scores. Times include finding matches, copying, prediction and cache replacement. They exclude training, file access, copying the session handle and checking equivalence.

We add the median time for each pair. Local reuse beat prefix reuse in 45 of 45 pairs. Edit time fell from 4.8391 to 1.4628 seconds. Including the original passes, elapsed time fell from 11.2442 to 7.8679 seconds. All 1,955,834 top-1 predictions matched a full calculation and the absolute difference in per-byte loss was at most 1e-12.

The network trained on four separate DSC Core files (`model.py`, `scoring.py`, `training.py`, `review.py`, UTF-8, LF) for 1,200 baseline Adam steps, batch size 256, seed 42. It predicted the actual next byte correctly 624,332 times (31.92%). A last-byte lookup table fit on the same training files got 575,977 correct (29.45%). Accuracy measures the predictor. The reuse algorithm changes speed while preserving its predictions. The earlier MLCodec example used a different training corpus.

### Training

[training.csv](training.csv) contains three wall and process CPU times per method for every seed. [training-pilot.csv](training-pilot.csv) is the earlier wall-only run. The method order alternates. For each method we sum the per-seed medians of three repeats. Speedup is baseline time divided by reuse time. The repeats use the same three seeds 41, 42 and 43. Each pair checks the final weights and validation loss. Measured time includes sampling, updates and cache construction, excluding validation and input loading.

- **Full training** uses the four latest pinned revisions of `src_c/fdl4.c` with 120 steps of 256 samples, learning rate 0.01 and Adam. The noise control uses the same total number of bytes drawn with seed 0. The comparison is baseline versus auto within a fixed sampler.
- **Head tuning** starts from a separate model trained on the newest pinned `src_c/ggufq.c` for 120 steps with seed 42. The newest `src_c/fdl4.c` supplies 80,445 positions. Both methods freeze the encoder and use the same shuffled order. The warm-up and initial model training are outside the tuning times.
- **Validation** uses all scorable positions of the newest pinned `src_c/fdli.c`. It is a separate file from the same project. Similar code may occur across files. No generalization to other projects is assumed.

[Interpret the results](../docs/TRAINING.md) before changing a sampler.

### Local Git example

[git-example.json](git-example.json) records a separate run on two commits in [MLCodec pull request 2](https://github.com/sofffik/mlcodec/pull/2). It counts work, without timing a hosted workflow. Run these commands on an LF checkout to reproduce it.

```sh
git -C ../mlcodec-history fetch origin refs/pull/2/head
dsc-core train dsc_core/model.py dsc_core/scoring.py dsc_core/training.py dsc_core/review.py --method baseline --steps 1200 --seed 42 -o check.npz
dsc-core review --repo ../mlcodec-history --base 04af0d38cf419e9d14b459e3630a1700256e3fbf --head 3224b0b5be27c4b7014838432a7b7e7d6deb6322 --model check.npz
```
