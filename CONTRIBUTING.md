# Contributing

## Report a bug

Open [an issue](https://github.com/sofffik/dsc-core/issues) with the version or commit (`pip show dsc-core`), the Python, PyTorch and
`transformers` versions, the operating system and GPU, the smallest example that shows the problem, and the whole error message. A streamed
or shared-prompt result that differs from the plain computation by more than rounding is a bug.

## Change the code

Talk about larger changes in an issue first. Contributions come under the [Apache License 2.0](LICENSE), as its section 5 says.

## Set up and test

Python 3.10 or later, from the root of a clone:

```sh
python -m pip install ".[hf]"
python -m unittest discover -s tests
```

The tests run on CPU. The CUDA tests run when a GPU is present. Without `transformers` many tests are skipped, so
install the `hf` extra as shown.

To test the installed package as GitHub does, install again after each change and run `python -I -m unittest discover -s tests -v`.
The VS Code adapter has its own test, which needs Node: `node --test examples/vscode/extension.test.js`.
[tests.yml](.github/workflows/tests.yml) lists all the other checks, such as the release files and the stored benchmark results.

A change is ready when:

1. All tests pass.
2. A new number about memory, time or quality has its raw file in `benchmarks/`, with its conditions.
3. The documentation names what changed, and `CHANGELOG.md` has a line about it.

## Where things are

| Path | Contents |
| --- | --- |
| `dsc_core/` | The Python package |
| `tests/` | Tests |
| `docs/` | Documentation |
| `examples/` | Small programs, notebooks and the VS Code adapter |
| `benchmarks/` | Benchmark programs and raw results |
| `release/` | Older wheels and demonstration files |
| `tools/` | Programs that build the notebooks and pictures |
