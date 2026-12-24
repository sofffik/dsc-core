# Security

## Supported versions

Fixes go into the latest version on `main`. The older wheels in `release/` get no fixes.

## Report a problem

Please do not describe a vulnerability in public. Open [an issue](https://github.com/sofffik/dsc-core/issues) that only says that you found a
security problem and in which part. The author answers there and agrees with you on a private way to send the details.

## What to know before you use files from others

- The training functions (`dsc_core.shared_prefix`, `dsc_core.stream`) work on a model that you loaded. Where it comes from is your choice.
  The package does not set `trust_remote_code`.
- The package does not call `torch.load` or `pickle`. Its own `.npz` checkpoints are read with `allow_pickle=False`. Arrays are checked, but
  there is no limit on file size, so a crafted file can use much memory. Load files you trust.
- The package downloads files in one case: `python -m dsc_core.tune_gpt2 --download`. It fetches pinned GPT-2 files from huggingface.co and
  checks their SHA-256.
- Without `--download`, `tune_gpt2` does not check the hashes of the files in `--model-dir`. It reads them locally and takes weights only from
  safetensors.
- `dsc-core review` runs your local `git` in the repository you name. It does not check out files. It does not replace that repository's Git
  settings, so use it on repositories you trust.
- `--cache-dir` is off by default. It stores predictions and losses computed from your files, so keep the folder private. Its checksums find
  damage. They do not protect from someone who can write to the folder.
- The VS Code adapter starts the Python program and the checkpoint that you choose. Choose only ones you trust.
- Notebooks and programs in `examples/` and `benchmarks/` are experiments. They can install packages or download models and data. Read them
  before you run them.
