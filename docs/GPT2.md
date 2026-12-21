# Training GPT-2 on repeated chunks

Suppose an update contains eight short passages from related files. If four passages start with exactly the same tokens, a deterministic language model will make the same predictions for all four inputs. DSC runs that input once, then gives each original example its full weight in the training loss.

This optional adapter works with the existing [pretrained GPT-2 small checkpoint](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). It uses all 124,439,808 trainable parameters. The byte model and the GPT-2 adapter have different training objectives. GPT-2 predicts the next token at every position, so the adapter keeps all position outputs.

## Try both experiments on a GPU

[Open the combined Colab notebook](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Both.ipynb), choose a GPU runtime and run all cells. It first runs the [eight 0.2.2 controls](../benchmarks/CONTROLS.md) at batch size 256. It then tests GPT-2 with batch size 8 and 32 input tokens per row. A final measurement compares time to a common validation target on real C revisions. Separate processes keep the two workloads from competing for GPU memory or changing one another's timings.

The notebook needs network access for the Python dependencies, six public source snapshots and about 523 MiB of model weights. It checks all data files and weights against their pinned SHA-256 digests. The language model reads token IDs from the files. No C source is built or executed. The final cell saves `dsc-both-results.json`, including any errors. An unavailable history download is recorded as an error even if the Python-only GPT-2 trials succeed. Treat each trial set separately.

## Fine-tune on local files and save the weights

Install the extra with `python -m pip install ".[gpt2]"` in a Python virtual environment. For a short CPU test use the two Python example files from this repository. Run from the repository root.

```sh
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --max-steps 2 -o ../tuned-gpt2
python -m dsc_core.tune_gpt2 release/after.py --model-dir ../tuned-gpt2 --max-steps 1 -o ../tuned-again
```

The first command downloads the pinned public weights if needed. The second reads the saved model and tokenizer locally. Each output directory must be new. Keep private checkpoints outside the repository. The training files stay on this machine. A checkpoint can retain information from them.

Replace the example paths with your own UTF-8 files. Drop `--max-steps` to train for one complete pass. Use `--epochs` for additional passes or `--device cuda` for a CUDA runtime. The default settings are eight windows per batch, 16 predicted tokens per full window and SGD with learning rate 0.00005. The model trains with dropout disabled. These are starting points for short experiments.

The reader visits corresponding offsets across files, then batches chunks of the same length. Adjacent chunks share a single boundary token. Every token after the first one in each file becomes a target exactly once per complete pass. Short tails get separate batches. No labels cross file boundaries. The model restarts its context for each window. This changes the training context compared with processing long documents as one sequence.

The output JSON reports original rows, encoded rows, supervised tokens, optimizer steps and training time. `mean_nll` is the mean loss over training targets when each was processed. It does not measure performance on unseen text. The saved folder contains Transformers weights in safetensors format, model configuration and tokenizer files. Continuing from that folder starts a new pass with fresh SGD and your specified learning rate.

## Local training example

From the source directory, install the optional dependencies in a virtual environment and fetch the pinned weights through the benchmark. Keep the weights in a separate directory.

```sh
python -m pip install ".[gpt2]"
python benchmarks/gpt2.py --device cpu --model-dir ../gpt2-local --download > python-only.json
python benchmarks/check_gpt2.py python-only.json
```

To call the adapter, supply one CPU tensor of token IDs. The following example trains one step on two copies of each input. Use a fresh local model directory containing only the verified files from the benchmark.

```python
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from dsc_core.causal import causal_loss

model = GPT2LMHeadModel.from_pretrained("../gpt2-local", local_files_only=True,
                                        use_safetensors=True).eval()
tokenizer = GPT2TokenizerFast(tokenizer_file="../gpt2-local/tokenizer.json")
ids = tokenizer.encode("Every target in this example contributes to the update. " * 8)
tokens = torch.tensor([ids[:17], ids[17:34]] * 2, dtype=torch.long)
optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
optimizer.zero_grad(set_to_none=True)
loss, encoded = causal_loss(model, tokens, method="adaptive")
loss.backward()
optimizer.step()
print(loss.item(), encoded)  # two distinct inputs, four original examples
```

## What must stay the same

- Use a deterministic model with independent rows. Call `eval()` to switch off standard dropout. Autograd still computes gradients. Both benchmark methods have dropout disabled. Runs with stochastic training dropout have different semantics.
- Pass unpadded fixed-length token IDs as a CPU `torch.long` tensor shaped `[batch, length + 1]`. Positions restart per row. The model must return logits at every position. There are no masked targets, additional prompts, cached states or per-row weights in this interface.
- Inputs include every token except the final one. Equal input rows share the first `length - 1` targets. Their last targets can differ. The grouped loss multiplies the shared terms by their count and looks up each actual last target separately. It divides by the original number of predicted tokens.
- `baseline` encodes each row. `grouped` always checks and groups equal inputs. `adaptive` groups only if at least one eighth of the rows can be skipped. The implementation compares full integer token sequences. It never carries activations across updates.
- The adapter assumes a single device and unmodified causal attention. Do not apply the byte model's local edit cache to GPT-2, where earlier tokens in the input can affect every later prediction.

## Low repetition in 0.4.0

On diverse inputs the adapter can skip the exact grouping operation. It computes one integer sum per row. If more than seven eighths of the sums are different, there cannot be enough duplicates to group. Otherwise it checks the full token IDs with `torch.unique`. Equal sums alone never authorize reuse. Use `--method baseline` to bypass both checks. The screen adds work on highly repetitive data, where `--method grouped` skips the screen and always groups exact matches.

## Time to a validation target

The [0.4.0 CPU trial](../benchmarks/target-cpu.json) asked whether faster updates save time before a specified improvement in validation loss. The target was fixed before training at 0.02 nats per token below the pretrained starting value of 4.521863. Both methods passed the target of 4.501863 at the first scheduled check, step two, for all four seeds.

| Median time to the first qualifying check | Baseline | Adaptive | Time saved | Adaptive wins |
| --- | ---: | ---: | ---: | ---: |
| Training only | 5.2200 s | 4.8898 s | 6.3% | 3/4 |
| Training and validation | 6.6914 s | 6.4546 s | 3.5% | 3/4 |

Savings use a ratio of median seconds. The median of the four paired ratios was 1.094× for training and 1.068× with validation. These are different statistics. The result measures a small, early improvement. The checks cannot determine whether either method reached the target at step one. Four pairs with mixed wins provide limited evidence about speed. They cannot establish a reduction in time to convergence.

- All runs started from the same public GPT-2 weights and used all parameters, float32, SGD at 0.00005, dropout disabled, one CPU thread, eight rows and 16 targets per row. Seeds 171–174 alternate which method runs first. Within each pair, the batches are identical.
- Training used four real revisions of `src_c/fdl4.c` at shared token offsets. At the first check, adaptive encoded 54 of the 64 input rows across the four seeds. All 1,024 target tokens contributed in both methods. The earlier three-step experiment used different seeds, learning rate, evaluation positions and duplicate frequency. Its timing should be interpreted separately.
- Validation used 256 targets from `src_c/fdli.c`. A separate test used 256 targets from `src_c/ggufq.c`. Each file supplied 16 nonoverlapping chunks spaced across it. Exact 16-token input matches in the training sources were excluded. Test inputs also excluded the chosen validation inputs.
- Validation ran every two updates through step eight. The first qualifying weights were evaluated on the test file. This extra evaluation was outside the timer and never used for checkpoint selection. If either method misses, the checker reports the miss and withholds the overall speedup. Training time includes optimizer setup and excludes model loading, warm-up, initial evaluation, tokenization and sampling.
- The test loss went from 4.298748 to a median of 4.249345 for both methods. The largest paired difference in mean test loss was below 0.0000005 nats per token. All runs continued to eight steps to check subsequent agreement. At step eight, median validation losses were 4.278320 and 4.278321.

To reproduce, use the same [pinned public history](../benchmarks/README.md) as the fixed-step test. The combined notebook also includes the validation experiment.

```sh
python benchmarks/gpt_target.py --device cpu --model-dir ../gpt2-local --download --repo ../mlcodec-history > target.json
python benchmarks/check_target.py target.json
```

## Paired CPU experiment in 0.3.0

Each pair reloads the same pretrained float32 checkpoint and sees identical batches in the same order. The benchmark alternates method order over four seeds. Each fit uses three SGD steps at learning rate 0.00001 with eight rows of 16 input tokens. All 128 next-token labels per step contribute. Timings include optimizer setup, grouping, transfers, forward and backward passes and updates. They exclude tokenization, checkpoint loading, warm-up and validation.

The varied workload samples four Python files independently. The constructed workload changes the default seed in four versions of one Python file. The history workload takes the same token offsets in four real revisions of `src_c/fdl4.c`. It does not realign shifted code. A separate slice of `src_c/fdli.c` supplies 64 validation targets. When run without history, the script uses `dsc_core/weights.py` for validation and omits the history comparison.

[Raw CPU measurements](../benchmarks/gpt2-cpu.json) include all 24 fits on PyTorch 2.16.0+cpu and Transformers 4.57.6. Times below are medians over four matching seeds. The relative change in time uses the ratio of medians. The paired ratio takes the median of the four individual baseline/DSC ratios.

| Workload | Baseline | Adaptive | Change in time | Paired ratio | Wins | Rows avoided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Different Python files | 6.808 s | 6.861 s | 0.8% longer | 0.997× | 1/4 | 0% |
| Constructed Python revisions | 7.242 s | 3.772 s | 47.9% shorter | 2.002× | 4/4 | 71.9% |
| Real C revisions | 7.924 s | 5.757 s | 27.3% shorter | 1.330× | 4/4 | 27.1% |

On real C revisions the model encoded 70 of 96 input rows across the four adaptive runs while retaining all 1,536 training targets. The maximum difference in mean validation loss across all workloads was below 0.0000016 nats per token. Top-1 predictions agreed at all 64 validation positions after each pair. The same validation positions were reused. The comparison checks the loss difference after each training step and on validation, with a tolerance of 0.001. The separate unit test also compares gradients against the standard Transformers label-shifting interface on a small GPT-2 configuration.

The measured benefit depends on how often the same complete context appears in one batch. Random inputs with no repeated rows saw no gain. The tests do not establish final model quality, time to convergence, GPU performance or speed on longer sequences. The benchmark discards each trained copy after measurement.

## Reproduction

Use the [pinned MLCodec history](../benchmarks/README.md) to include the real revisions. The recorded CPU run used the equivalent verified files through `--snapshots`. Each workload reports the median elapsed time, median of matched speed ratios, win counts, loss differences and the number of encoded rows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/gpt2.py --model-dir ../gpt2-local --download --device cpu --steps 3 --batch-size 8 --length 16 --repeats 4 --repo ../mlcodec-history > paired.json
python benchmarks/check_gpt2.py paired.json
```

The [separate GPT-2 workflow](../.github/workflows/gpt2.yml) runs on changes to the adapter and benchmark and can be started manually. It compares gradients on a small Transformers configuration and runs a short CPU experiment on the actual pretrained model. The [regular tests](../.github/workflows/tests.yml) also check the recorded report. Neither workflow uses a GPU. The model weights are downloaded from the original publisher and are excluded from this repository.
