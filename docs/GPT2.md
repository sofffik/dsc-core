# Fine-tuning GPT-2 on local files

Suppose an update contains eight short passages from related files. If four passages start with exactly the same tokens, a deterministic language model will make the same predictions for all four inputs. DSC runs that input once, then gives each original example its full weight in the training loss.

This optional adapter works with the existing [pretrained GPT-2 small checkpoint](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e). It uses all 124,439,808 trainable parameters. The byte model and the GPT-2 adapter have different training objectives. GPT-2 predicts the next token at every position, so the adapter keeps all position outputs.

## Shared prefixes on CPU

If several examples start the same way, GPT-2 makes the same predictions until their inputs diverge. Version 0.9.0 can evaluate that shared start once per batch. Each original target still contributes to the loss. This includes multiple valid next tokens at the same branch point. The change affects training. It does not cache answers across requests.

### Try the two example files

Install the GPT-2 extra from the project root. The first command after installation downloads only the verified tokenizer. The second also downloads the model if needed and writes a new checkpoint.

```sh
python -m pip install ".[gpt2]"
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --method prefix --length 80 --batch-size 2 --max-steps 1 --plan-only
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --method prefix --length 80 --batch-size 2 --max-steps 1 --threads 4 --update auto --private-weights -o ../prefix-example
```

The first 80 inputs in each file share 79 tokens. At the first difference, each branch needs one more position. Expect 81 encoded positions for 160 training targets. Both rows remain distinct. This short example demonstrates the count. Use more steps for timing.

| Question | Field to read |
| --- | --- |
| Would prefix sharing help in my current order? | Compare `ordered_positions` with `adaptive_ordered_positions` in the prefix preview. Equal counts mean the simpler default has the same coverage. |
| Would changing batch order help? | Compare `auto_positions` with `ordered_positions`. Compare `adaptive_auto_positions` for the previous method on its own schedule. |
| How much work reached the model? | Training reports `encoded_positions` and the fraction `positions_avoided` relative to `targets`. In a tree, `encoded` counts distinct complete paths, so row counts alone miss partial reuse. |
| Was training faster? | Compare `train_s`, `tokens_per_s` and `peak_rss_bytes` at identical settings. Check loss on separate files. A dense attention mask can cost more than the saved work. |

### What runs inside a step

The model reads one input per tree node. A node is identified by its parent and token ID. Each node sees itself and its ancestors through a boolean node mask passed to the model's attention (since 0.10.0 this works for any `transformers` decoder without sliding-window layers, not only GPT-2, and in any dtype; see `dsc_core.shared_prefix.tree_loss`). Position IDs follow the original depth. Matching suffixes after different starts stay separate. The loss indexes each original next token at its own node, adds up all contributions and divides by the original target count. This is full next-token supervision including the prompt. Floating-point summation order can change.

- Version 0.9.0 required stock GPT-2 on CPU, float32 or float64, eager or SDPA attention, with dropout, checkpointing and autocast disabled; 0.10.0 lifts the model, device, dtype and checkpointing limits (dropout must still be off). The trainer selects evaluation mode and keeps autograd active. The optional prefix path accepts direct SGD, standard SGD, in-backward SGD and standard AdamW. The timed optimizer comparison uses plain SGD throughout.
- Each batch must have at most 4,096 input positions for tree planning. The tree must fit both the model context and a 1,024-node cap. The trainer uses the tree only if it saves at least one eighth of the positions left by whole-row adaptive grouping. Otherwise it uses that ordinary adaptive path. These limits bound planning and mask size. They cannot guarantee a speedup.
- With `--batching auto`, the planner compares the original order, packing equal inputs together and sorting by input tokens to bring shared starts together. It moves entire examples only for a strict reduction in encoded positions. This may change the SGD trajectory. Use the default ordered batches for comparisons against a reference.
- The [CPU comparison](../benchmarks/COMPETITION.md) includes real files, a controlled branch workload and independent optimizers. Prefix reuse has prior work in [DPO prefix sharing](https://arxiv.org/abs/2410.20305) and [Tree Training](https://arxiv.org/abs/2511.00413). This implementation targets short, unpadded GPT-2 batches and uses a dense mask.

## Choose an update and optimizer

Version 0.8.0 adds automatic update selection and an optional AdamW optimizer. A local CPU can run both examples below. Start at the repository root. Use a new output directory for every fit.

```sh
python -m pip install ".[gpt2]"
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --threads 4 --update auto --private-weights --max-steps 6 -o ../sgd-example
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --threads 4 --optimizer adamw --weight-decay 0.01 --update auto --private-weights --max-steps 6 -o ../adamw-example
```

Keep the default `--optimizer sgd --update standard` for a reference run. To compare CPU implementations of the same optimizer, use the same learning rate, files, batch order and weight copy setting. With limited RAM, leave off `--private-weights`. The example files are small enough for a quick check. Use more data and a separate validation file before deciding how to train your own model.

| When you request `--update auto` | Selected update | Reason in the JSON output |
| --- | --- | --- |
| AdamW on any supported device | `standard` | `adamw` |
| Plain SGD on a supported CPU GPT-2 with small temporary matrices | `direct` | `short_context` |
| Same model with larger temporary matrices | `in-backward` | `factor_memory` |
| Other models, devices or unsupported direct settings | `standard` | `unsupported_model` |

The choice is made once before the first update. `requested_update` holds the requested mode and `update` holds the one used. The option keeps examples in their original order. The separate `--batching auto` option can change their order.

### Input length and memory

For eligible CPU models, the trainer estimates the storage for projection inputs and output gradients plus token IDs and embedding gradients at the configured full batch size. Each projection contributes the sum of its input and output widths times the number of token positions and the bytes per value. Version 0.8.1 picks direct updates if this total (`factor_bytes`) fits within the combined size of the dense matrix gradients it replaces (`matrix_gradient_bytes`). The shared embedding and output matrix count once. The output also reports the largest single gradient (`largest_gradient_bytes`).

The 0.8.0 rule compared all factors with the largest single gradient. That switched away from direct updates too early in our short runs. For GPT-2 small at float32, the largest gradient takes 147.2 MiB and the combined gradients take 471.2 MiB. At eight rows per batch the factor estimate grows from 97.3 MiB at 16 tokens to 389.2 MiB at 64 tokens, then 778.3 MiB at 128 tokens.

We [timed both methods](../benchmarks/gpt-context-cpu.json) in fresh processes on the same four Python source files. Each run used four CPU threads, eight rows per batch, four SGD steps and a timed copy of the weights. The final column applies the revised rule to these shapes.

| Tokens per row | Direct time | In-backward time | Direct peak RSS | In-backward peak RSS | Auto in 0.8.1 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 4.747 s | 5.139 s | 1,416 MiB | 1,674 MiB | direct |
| 64 | 8.421 s | 8.782 s | 1,809 MiB | 1,954 MiB | direct |
| 128 | 18.173 s | 17.729 s | 2,655 MiB | 2,664 MiB | in-backward |

Direct used less memory and finished earlier at 32 and 64 tokens. At 128 tokens in-backward took 2.4% less time with a slightly higher peak. The largest difference in mean training loss within a pair was below 0.00003. Each pair ran once. Treat close timings as provisional. Compare within each row because the number of targets changes with length.

This rule uses tensor sizes. It does not time your computer or predict peak process memory. Activations, allocator behavior, temporary buffers, repeated rows and partial batches can all change actual usage. Direct updates now release each matrix's temporary tensors when consumed, starting with the large output layer.

### What AdamW changes

AdamW tracks a moving average of each gradient and its square. This can change both the speed of learning and the final predictions. The trainer uses PyTorch AdamW with one parameter group, default betas and epsilon, and weight decay of 0.01 unless specified. Decay applies to all parameters with gradients including normalization parameters and biases. Use `--weight-decay 0` to disable decay. Plain SGD accepts only zero decay.

AdamW keeps both moment estimates across all steps and epochs of one call. For 124,439,808 float32 parameters, the two moment tensors alone take about 949 MiB. Saving writes the model and tokenizer. A later training command starts a fresh optimizer. Direct and in-backward updates support plain SGD only. AdamW uses standard updates even with automatic selection.

## Training for 100 steps

We tested whether the CPU update could save time across a longer job while keeping the SGD predictions close to plain PyTorch. The [raw report](../benchmarks/gpt-long-cpu.json) covers the full GPT-2 small model on an AMD EPYC 9V74 with four threads, PyTorch 2.16.0+cpu and Transformers 4.57.6. Each method started with the same 124,439,808 parameters, float32, no dropout, learning rate 0.00005 and a timed copy of the checkpoint weights.

- Training used 800 distinct 16-token inputs sampled without replacement from 841 Python windows. Each of the 100 updates covered eight rows and 128 next-token targets. No method could save work by merging duplicate rows. The input order and target tokens were identical in all four runs.
- Validation used 512 targets from `dsc_core/review.py` every ten steps. The target was a drop of 0.15 nats per token from the initial validation loss. The final test used 512 different targets from `dsc_core/cli.py` after step 100. Matching input windows from the training files were excluded, as were matches between the two evaluation samples.
- Each method ran once in a separate Linux process. In order, the runs used plain PyTorch SGD, automatic SGD, in-backward SGD and standard AdamW. All ran to step 100, even after hitting the target. Varying host load and the fixed order can affect comparisons.
- The training timer covers the weight copy, optimizer setup and updates on prepared batches. Model loading, tokenization, data selection and evaluation are outside this timer. Time to target adds all scheduled validation checks through the first measured hit. Peak RSS includes loading, training and evaluation. Saving was outside this benchmark.

![Training throughput and validation loss every ten steps](gpt-long.svg)

| Method | Training | Tokens/s | Peak RSS | Time to target | Final validation loss | Final test loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch SGD | 87.951 s | 145.54 | 1,835 MiB | 10.833 s | 4.000744 | 4.140688 |
| In-backward SGD | 87.807 s | 145.77 | 1,583 MiB | 10.081 s | 4.000744 | 4.140688 |
| Auto SGD (direct) | 60.136 s | 212.85 | 1,457 MiB | 7.771 s | 4.000744 | 4.140687 |
| AdamW | 95.358 s | 134.23 | 2,788 MiB | 12.890 s | 3.366325 | 3.027501 |

Automatic SGD took 31.6% less training time and used 20.6% less peak memory than plain PyTorch SGD. The three SGD methods chose the same highest-probability token at all 512 test positions. The maximum absolute difference in training, validation or test loss was below 0.000002 nats per token. This compares update methods. Version 0.7.0 already offered manual direct updates.

All four runs crossed the target of 4.760965 at the first scheduled check, step 10. We cannot tell which step crossed it first. AdamW had already reached 3.741912 at that check, below the validation loss any of the SGD methods reached by step 100. AdamW used weight decay of 0.01 and changed 32 of the 512 final top predictions relative to SGD. The learning rate was fixed for all methods. No optimizer was tuned separately.

Lower loss means better next-token prediction on these particular files. The graph shows one of the three SGD curves because they overlap at this scale. [Repeat the measurements](../benchmarks/README.md#version-080-training-for-100-steps) before choosing a method for other data or hardware.

## Direct matrix updates on CPU

When the same input occurs only once, grouping cannot save any model work. Version 0.7.0 changes a different part of training. Take a projection whose input is X and weight is W. Its output is XW. If G is the gradient arriving at the output, the matrix gradient is XᵀG. Plain SGD subtracts the learning rate times this matrix from W. The direct option passes Xᵀ and G straight to PyTorch's `addmm_` operation with a negative learning rate. It skips writing and reading a separate dense weight gradient for every projection.

PyTorch still computes the input gradients. The trainer waits for backward to finish before changing weights. It keeps the input and output gradient of each projection until that update. The output layer and input token embedding share one parameter. The trainer applies the full vocabulary contribution, combines repeated input token IDs and adds their contributions to that same parameter. Biases, normalization parameters and position embeddings receive ordinary SGD updates. No target is dropped.

Run the example from the project root. For a comparison, repeat on the same model and files with `--update in-backward` and a different output directory. Keep the other flags the same.

```sh
python -m pip install ".[gpt2]"
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --threads 4 --update direct --max-steps 6 -o ../tuned-direct
```

Use `direct` with the stock GPT-2 language model, tied embeddings, fully trainable CPU float32 or float64 weights and dropout disabled. Leave batching ordered for a speed comparison. You can also combine it with `--batching auto` when inputs repeat. Direct updates alone keep the sample order unchanged.

For a short CPU job, also try adding `--private-weights`. A checkpoint can map its weights directly from a file. The first time training writes to a page, the operating system may need to copy it. A matrix update can trigger many such copies. This option copies the weights into writable memory in one pass before training. The timer includes the copy. Both sets of weights may occupy RAM briefly. Leave the flag off if memory is tight.

The flag works with all three CPU update methods in the command line trainer. The command owns the freshly loaded model and copies the tied parameter once. The Python function `fine_tune` keeps the caller's parameter storage in place. Neither path changes the source checkpoint.

This implementation assumes one complete forward and backward pass per SGD step. It does not support mixed precision, adapters, frozen layers, gradient checkpointing, gradient accumulation across steps, clipping or distributed training. Use the trainer with the original model structure. The context temporarily suppresses autograd for the large matrices and restores the parameter flags and module hooks on exit. An incomplete backward pass fails before the matrix updates start. Reload the checkpoint after an error during an update. The command only saves a successful fit.

### Warm model on unique inputs

We used all 124,439,808 trainable GPT-2 parameters, four CPU threads and float32. Each trial sampled 24 distinct 16-token inputs without replacement from 841 unique Python fragments. All three methods started at the same checkpoint, ran one training step to warm up and timed the next two updates, covering 256 target tokens. Six trials covered all six method orders. All input rows were unique in each trial.

| Method | Median seconds | Target tokens/s | Median backward and update time |
| --- | ---: | ---: | ---: |
| Plain PyTorch | 1.834 | 139.6 | 1.255 s |
| 0.6.0 in-backward | 1.520 | 168.4 | 1.042 s |
| 0.7.0 direct | 1.306 | 196.0 | 0.803 s |

The direct method finished first in all six trials. Median total time fell 14.1% from 0.6.0 and 28.8% from PyTorch. The direct update's largest absolute training loss difference from PyTorch was below 0.000001. These timings exclude setup, loading, the first update and validation. The columns are separate medians. [Inspect the six trials](../benchmarks/gpt-direct-warm-cpu.json).

The retained factors grow with sequence length and batch size. In particular the output gradient spans the whole vocabulary. These measurements apply to short contexts. They cannot establish savings on long sequences, final model quality, GPU speed or time to convergence.

### Short jobs including the first update

We repeated the [fresh-process protocol](#speed-results-in-060) with the 0.6.0 wheel, the new direct method and plain PyTorch. The training timer includes optimizer setup, batch planning and the first weight update. Initial model loading, tokenization, validation and saving are outside this timer. Each workload used three starting points, with a different method going first each time. Times are medians and memory is the highest process RSS across the three trials. The PyTorch control clears gradients before validation. The two DSC methods encode the same number of input rows and all methods use the same examples in the same order.

With the [original checkpoint storage](../benchmarks/gpt-direct-cpu.json), direct updates took 10.2% longer than 0.6.0 on the Python batches and 13.7% longer on the C revisions. Peak memory fell by 366 and 346 MiB respectively. Direct won one of three timings against 0.6.0 on Python and none on the C revisions. When the first update is a large part of the job, the warm results alone can be misleading.

| Inputs | Update | Training time | Tokens/s | Peak RSS | Time to target |
| --- | --- | ---: | ---: | ---: | ---: |
| Different Python inputs, four steps | PyTorch | 7.120 s | 71.91 | 1,879 MiB | 5.864 s |
| | 0.6.0 in-backward | 4.619 s | 110.86 | 1,654 MiB | 5.473 s |
| | 0.7.0 direct | 5.088 s | 100.64 | 1,288 MiB | 5.981 s |
| C revisions, eight steps | PyTorch | 10.494 s | 97.58 | 1,878 MiB | 10.729 s |
| | 0.6.0 in-backward | 6.510 s | 157.30 | 1,634 MiB | 4.861 s |
| | 0.7.0 direct | 7.400 s | 138.37 | 1,288 MiB | 7.315 s |

Time to target includes the validation checks up to the first drop of 0.08 nats per token on 256 held-out targets. A run that reaches this threshold early can continue training after the first hit. All methods reached it in all six fits per method. The largest absolute difference in training or validation loss from PyTorch was below 0.000004 and all 1,536 final top predictions matched for direct updates. The same 256 positions were checked repeatedly.

### Short jobs with a writable copy

We ran a [second comparison](../benchmarks/gpt-direct-private-cpu.json) with the same data, model and order. All three methods paid for one copy of the checkpoint parameters inside the training timer. The benchmark applied this preparation to the older wheel as well. Host load could also affect differences between the two tables because the two experiments ran at different times.

| Inputs | Update | Training time | Tokens/s | Peak RSS | Time to target |
| --- | --- | ---: | ---: | ---: | ---: |
| Different Python inputs, four steps | PyTorch | 3.881 s | 131.92 | 1,817 MiB | 4.439 s |
|  | 0.6.0 in-backward | 5.505 s | 93.01 | 1,585 MiB | 7.033 s |
|  | 0.7.0 direct | 3.266 s | 156.77 | 1,460 MiB | 4.160 s |
| C revisions, eight steps | PyTorch | 7.694 s | 133.09 | 1,828 MiB | 6.873 s |
|  | 0.6.0 in-backward | 4.482 s | 228.49 | 1,585 MiB | 3.662 s |
|  | 0.7.0 direct | 3.401 s | 301.05 | 1,460 MiB | 3.363 s |

Direct beat in-backward in all six fits with the copy. Median training time fell 40.7% on the Python batches and 24.1% on the C revisions. Median time to the early validation target fell 40.8% and 8.2% respectively. Against PyTorch, direct won two of three Python fits and all three C fits. On C revisions both DSC methods also saved work by encoding 85 rows out of 192. All 1,536 final top predictions agreed with PyTorch and the maximum loss difference stayed below 0.000004.

The copy raised the direct method's measured peak by about 172 MiB on both workloads. On a memory-limited system, start with `--update direct` alone. For short CPU runs with more RAM, try `--update direct --private-weights` and compare the time for your whole job. Three short runs cannot predict the size of a gain on a different host. [Reproduce all three experiments](../benchmarks/README.md#version-070-direct-cpu-updates).

## Measure speed and peak memory

Version 0.6.0 adds an optional way to update the model. With ordinary SGD the model stores the gradients for all its parameters before applying them. With `--update in-backward`, PyTorch updates each parameter and releases its gradient as soon as that gradient is complete. A tied input and output embedding gets one update after both contributions arrive. Even a batch of entirely different examples can use this mode.

From the source directory, run both commands with the same checkpoint and input files. Each output directory must be new. The first command downloads public GPT-2 once. No training input is uploaded.

```sh
python -m pip install ".[gpt2]"
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --threads 4 --max-steps 4 --update standard -o ../tuned-standard
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --threads 4 --max-steps 4 --update in-backward -o ../tuned-fast
```

- `train_s` covers the training loop including planning and optimizer setup. `tokens_per_s` divides all supervised tokens by that time. Loading, tokenizing and saving are outside the timer.
- `peak_rss_bytes` is the Linux process high-water mark through the end of training, including imports and model loading. `peak_cuda_bytes` is the peak PyTorch allocation on the selected CUDA device, starting with the loaded model. Unavailable readings are null. Run each command in a separate process to compare peaks.
- Keep `--update standard` for the original update sequence. You can select either update independently of `--batching auto`. The latter can change the order of examples, while the update option alone keeps it fixed.
- Use the in-backward option for plain single-device SGD with one backward pass per update. It assumes dense gradients and no gradient clipping, cross-step accumulation, recomputation or distributed reduction. If backward fails, some weights may already have changed in memory. Reload the last good checkpoint before retrying. The CLI saves weights only after successful training and a finite-weight check.

The planner now checks a whole window for distinct token sums before comparing full inputs. Any equal sums trigger an exact comparison. A collision never merges different inputs. The loss uses a single indexing operation for repeated targets to reduce temporary work during backpropagation.

## Speed results in 0.6.0

The [recorded experiment](../benchmarks/gpt-speed-cpu.json) compares three implementations on the same input rows and next-token labels. Three seeds selected runs of four consecutive batches from the varied Python files and eight from 13 real C revisions. Every fit ran in a new process, with four CPU threads, float32, eight rows per batch, 16 supervised tokens per row, dropout disabled and SGD at 0.00005. All 124,439,808 parameters were trainable. Each method ran first, second and last once per workload.

| Data | Method | Training s | Target tokens/s | Peak RSS MiB | Encoded rows | Time to target s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C revisions | Plain PyTorch | 8.202 | 124.84 | 1,889 | 192 | 8.220 |
| C revisions | DSC 0.5.0 | 6.604 | 155.07 | 1,872 | 85 | 4.969 |
| C revisions | DSC 0.6.0 in-backward | 5.977 | 171.34 | 1,618 | 85 | 4.786 |
| Different Python files | Plain PyTorch | 11.374 | 45.01 | 1,871 | 96 | 14.127 |
| Different Python files | DSC 0.5.0 | 5.001 | 102.39 | 1,876 | 96 | 5.927 |
| Different Python files | DSC 0.6.0 in-backward | 5.103 | 100.34 | 1,655 | 96 | 5.610 |

The PyTorch reference used dense cross-entropy and plain SGD. It received the common batch order directly. Both DSC variants paid for planning the order and checked their output against it. The previous implementation came from the pinned 0.5.0 wheel. Both DSC variants used adaptive sharing and a lookahead of eight batches. The new variant also uses the revised loss and immediate SGD updates.

- The table gives median time across three fits, total encoded rows and maximum Linux process RSS across fits, including validation and model loading. Training time covers setup of each optimizer or its hooks, planning and updates. It excludes process startup, reading the model, tokenization, initial evaluation, validation and saving. Throughput counts every target token, including those with shared inputs.
- The fixed quality threshold was 0.08 nats per token below the initial loss of 4.316604, checked every two steps on 256 targets from a separate file, `src_c/ggufq.c`. Exact 16-token input matches with training were excluded. Time to target adds all validation checks up to the first hit. All methods hit on the same steps in each trial. They continued through the same fixed number of updates. This is an early validation milestone.
- On C revisions, 0.6.0 beat 0.5.0 in three of three fits, with median training time down 9.5% and time to target down 3.7%. Both DSC versions shared the same inputs. Across checks, the maximum absolute difference from PyTorch in mean training or validation loss was below 0.000003. All 768 final top predictions agreed in each workload, counting the same 256 positions three times.
- No row repeated in the varied trials. The fast version beat 0.5.0 in two of three fits but its median was 2.0% slower. All training and validation losses matched. The large timing gap to plain PyTorch on this workload is unexplained. The same dense model computation ran in every case. The gap cannot be attributed to removing repeated rows.

### Warm model control on unique inputs

The [follow-up experiment](../benchmarks/gpt-steady-cpu.json) ran in a single process to check the surprising varied-input timing. We sampled 24 distinct inputs per trial from a pool of 841 Python fragments. The six trials covered all six method orders. Each fit reloaded the same checkpoint, trained one warm-up step and timed the following two steps on 256 target tokens. There was no validation inside these timed blocks. The checker compares all three training losses in each fit.

| Method | Median seconds | Tokens/s | In-backward wins against this method |
| --- | ---: | ---: | ---: |
| Plain PyTorch | 1.691 | 151.39 | 3/6 |
| DSC 0.5.0 update and loss | 1.769 | 144.71 | 5/6 |
| DSC 0.6.0 in-backward | 1.735 | 147.51 | — |

With a warm model, 0.6.0 took 1.9% less time than 0.5.0 and 2.6% more than plain PyTorch. The large apparent advantage over PyTorch in fresh processes did not repeat. The median planner time in this control was below one millisecond for both versions. On unique data the strongest result is lower peak memory in the separate-process comparison. Neither short trial establishes a reliable speed gain on unique inputs.

### Sparse input embedding experiment

A [second warm run](../benchmarks/gpt-sparse-cpu.json) tested sparse gradients for the input embedding only. GPT-2 still used its tied dense output head and the full vocabulary. We kept the same six seeds and one-step warm-up. This time we rotated plain PyTorch, 0.6.0 in-backward and the sparse variant. Median times were 1.812, 1.525 and 1.508 seconds respectively. The sparse variant won just two of six comparisons with the regular in-backward variant. Its 1.1% median time reduction was smaller than the variation between runs. It remains a benchmark option only.

The ranking of plain PyTorch and in-backward changed between warm runs. Treat small timing differences on unique data as inconclusive. Test on the intended hardware before choosing an update mode.

[Reproduce the CPU measurements](../benchmarks/README.md#version-060-speed-memory-and-time-to-target). These measurements are separate from the older one-thread trials. Neither long-run quality nor a speed gain on CUDA has been established.

## Try both experiments on a GPU

[Open the combined Colab notebook](https://colab.research.google.com/github/sofffik/dsc-core/blob/main/examples/DSC-Core-Both.ipynb), choose a GPU runtime and run all cells. It first runs the [eight 0.2.2 controls](../benchmarks/CONTROLS.md) at batch size 256. It then tests GPT-2 with batch size 8 and 32 input tokens per row. A final measurement compares time to a common validation target on real C revisions. Separate processes keep the two workloads from competing for GPU memory or changing one another's timings.

The notebook needs network access for the Python dependencies, six public source snapshots and about 523 MiB of model weights. It checks all data files and weights against their pinned SHA-256 digests. The language model reads token IDs from the files. No C source is built or executed. The final cell saves `dsc-both-results.json`, including any errors. An unavailable history download is recorded as an error even if the Python-only GPT-2 trials succeed. Treat each trial set separately.

## Preview batch order on CPU

A team has several versions of one file. The same function appears in all of them. The ordinary reader already places matching offsets together. Sometimes two identical inputs land on opposite sides of a batch boundary. In version 0.5.0, DSC can bring them together before an update. It still uses every next-token label, even when two versions continue differently.

Install the optional dependencies from the repository root with `python -m pip install ".[gpt2]"`. Run a preview before downloading weights. This example deliberately places the same model source in two different batches to make the effect visible.

```sh
python -m dsc_core.tune_gpt2 release/before.py dsc_core/model.py release/after.py dsc_core/model.py --batch-size 2 --max-steps 2 --model-dir ../gpt2-local --download --plan-only
```

The preview downloads only the verified tokenizer (about 1.3 MiB). It writes no trained model. The first two batches contain four rows and 64 target tokens. With the original order the model would encode four rows. With automatic grouping it would encode two. In actual use, pass your files once each. Keep the same file order, lengths, batch size, step limit and lookahead when comparing preview and training. A tokenizer-only preview assumes the standard 1,024-position GPT-2 limit. A local model configuration can specify a different limit.

| Preview field | What it means |
| --- | --- |
| `rows` and `targets` | All input examples and next-token labels in the requested training run |
| `ordered_encoded` | Rows encoded after sharing inside the original batches |
| `auto_encoded` | Rows encoded after the planner also considers rearranging nearby examples |
| `extra_rows_avoided` | Additional rows saved by changing batch order |
| `extra_fraction` | Additional rows saved divided by `ordered_encoded` |
| `suggested_batching` | Suggests trying `auto` when it would save at least 1% of ordered rows, or positions for `prefix`. This is a heuristic for the preview only. |

To train the same example, replace `--plan-only` with `--batching auto -o ../tuned-auto`. Keep `--download` for the first training run to fetch the remaining weights. Leave out `--download` when using your own local checkpoint.

### How the planner works

- `--batching ordered` is the default. Choose it for reproducible order, curricula or workflows that depend on the previous SGD trajectory. `--method baseline` always keeps the original order.
- `--batching auto --lookahead 8` considers at most eight consecutive batches of exactly the same shape at a time. It compares all input token IDs, excluding only the last label. A fragment that moves by whole chunks can still match. An insertion that changes the chunk boundaries can prevent matching.
- For each block it tries grouping in first-seen order and packing larger groups first with single examples filling spare space. It changes order only when the method would encode fewer rows across the block. Prefix mode uses encoded positions instead and also tries sorting by input tokens. Ties preserve the original order. A lookahead of one disables rearrangement. Larger windows use more memory and can move examples farther.
- The step limit applies before planning. The planner never moves examples across epochs or changes the number of updates. The file reader keeps all tokenized files in memory. The extra planning buffer is bounded by the lookahead.
- Changing which examples share an SGD update can change the final weights. Use a separate validation file and compare quality before adopting this setting. The planner can save model work while taking extra CPU time itself.

## Batch order results

### Full-epoch input counts

The [scan](../benchmarks/gpt-scan-cpu.json) used all 51 verified snapshots of six MLCodec files. Each path was processed separately, with its versions together. Every pass covered exactly 1,040,901 target tokens, including short final fragments. The percentages below describe the share of input rows that could avoid a separate model encoding. A short tail and a full row each count once. The scan does not measure elapsed time.

| Tokens per full row | All rows | Encoded in order | Encoded with auto | Share avoided in order | Share avoided with auto |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 65,083 | 47,671 | 45,053 | 26.75% | 30.78% |
| 64 | 16,292 | 12,136 | 11,749 | 25.51% | 27.88% |
| 128 | 8,161 | 6,103 | 5,934 | 25.22% | 27.29% |
| 256 | 4,092 | 3,075 | 2,994 | 24.85% | 26.83% |
| 512 | 2,055 | 1,558 | 1,513 | 24.18% | 26.37% |

At 16 tokens the new planner saved an additional 2,618 encodings, or 5.49% of the previous 47,671. After shuffling the same rows within length buckets using seed 71, sharing within batches skipped 1.19% and automatic planning skipped 4.56%. Eight batches of lookahead cannot recover all matches scattered across a corpus. Four unrelated Python files had no matches at lengths 64 through 512 with either order.

### Paired CPU training

The [timed trial](../benchmarks/gpt-order-cpu.json) compared the 0.4.0 ordering with automatic planning. Both used the same adaptive loss, a batch size of eight, 16 input tokens per row and all 124,439,808 GPT-2 parameters. Each pair started from the same checkpoint and used exactly the same examples and labels. The planner considered up to eight batches. Training used float32, one CPU thread, SGD at 0.00005 and no dropout.

| Training data | Steps | Ordered | Auto | Auto wins | Encoded rows across four fits, ordered → auto | Median validation loss, ordered → auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 revisions of one C file | 8 | 12.242 s | 10.992 s | 4 of 4 | 147 → 130 | 4.156746 → 4.156502 |
| Four different Python files | 4 | 9.513 s | 10.031 s | 1 of 4 | 128 → 127 | 4.168673 → 4.168673 |

Median training time fell by **10.2%** for related versions and rose by **5.4%** on the varied files. Total times include the planner, optimizer setup, forward pass, backward pass and SGD updates. They exclude tokenization, forming the original batches, loading weights, warm-up, validation and saving. In three of the four varied pairs, the planner left every batch unchanged. The timing difference includes host variability. It does not isolate the cost of planning. The 1% preview suggestion is a conservative rule of thumb chosen after this pilot. It does not predict a speedup.

- Seeds 271 through 274 selected contiguous runs of complete batches from the actual file reader. C trials used `src_c/fdl4.c`. Python trials used the four files in [gpt_data.py](../benchmarks/gpt_data.py). Seeds 271 and 272 selected the same Python start, so the varied test covered three distinct slices. Run order alternated after a separate warm-up pair.
- The validation file was `src_c/ggufq.c`. Sixteen nonoverlapping chunks supplied 256 target positions, with exact 16-token input matches in the training sources excluded. All pairs reused those positions. The largest absolute difference in mean validation loss on C revisions was 0.001404 nats per token or less. One of 1,024 paired top predictions differed across the four checks. On the varied files the maximum gap was below 0.000053 and the top predictions agreed.
- This short pilot measures fixed-step training. It cannot establish quality at convergence, time to a target, performance on long sequences or GPU speed. [Reproduce the experiments](../benchmarks/README.md#version-050-batch-order-on-cpu).

## Fine-tune on local files and save the weights

Install the extra with `python -m pip install ".[gpt2]"` in a Python virtual environment. For a short CPU test use the two Python example files from this repository. Run from the repository root.

```sh
python -m dsc_core.tune_gpt2 release/before.py release/after.py --model-dir ../gpt2-local --download --max-steps 2 -o ../tuned-gpt2
python -m dsc_core.tune_gpt2 release/after.py --model-dir ../tuned-gpt2 --max-steps 1 -o ../tuned-again
```

The first command downloads the pinned public weights if needed. The second reads the saved model and tokenizer locally. Each output directory must be new. Keep private checkpoints outside the repository. The training files stay on this machine. A checkpoint can retain information from them.

Replace the example paths with your own UTF-8 files. Drop `--max-steps` to train for one complete pass. Use `--epochs` for additional passes or `--device cuda` for a CUDA runtime. The default settings are eight windows per batch, 16 predicted tokens per full window and SGD with learning rate 0.00005. The model trains with dropout disabled. These are starting points for short experiments.

The reader visits corresponding offsets across files, then batches chunks of the same length. Adjacent chunks share a single boundary token. Every token after the first one in each file becomes a target exactly once per complete pass. Short tails get separate batches. No labels cross file boundaries. The model restarts its context for each window. This changes the training context compared with processing long documents as one sequence.

The output JSON reports original rows, encoded rows, supervised tokens, optimizer steps and training time. `mean_nll` is the mean loss over training targets when each was processed. It does not measure performance on unseen text. The saved folder contains Transformers weights in safetensors format, model configuration and tokenizer files. Continuing from that folder starts a new pass with a fresh optimizer and your specified learning rate.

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
- Inputs include every token except the final one. Equal input rows share the first `length - 1` targets. Their last targets can differ. The grouped loss now looks up one log probability per original target, including each actual final label. It averages over the original number of predicted tokens. Gradients for repeated targets accumulate in at least float32.
- `baseline` encodes each row. `grouped` always checks and groups equal inputs. `adaptive` groups only if at least one eighth of the rows can be skipped. The implementation compares full integer token sequences. It never carries activations across updates.
- `prefix` reuses matching starts on CPU GPT-2 with the causal mask described [above](#shared-prefixes-on-cpu). Use `causal_loss_stats(model, tokens, 'prefix')` from `dsc_core.causal` to get the loss, logical row count and encoded position count.
- The adapter assumes a single device and causal attention. Do not apply the byte model's local edit cache to GPT-2, where earlier tokens in the input can affect every later prediction.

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
