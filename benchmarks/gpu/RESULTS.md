# GPU results (branch `gpu-comparisons`)

Predictions were written before every run: [PREDICTION.md](PREDICTION.md). Raw lines: [results/](results/).
Summaries are produced by `python analyze.py results/<file>.jsonl`. "Paired" = same seed, same batches.

## 1. Laptop RTX 4050 (6 GB), 2026-12-22 — GPT-2 small shape, random weights, byte tokens

Random weights and byte tokens because the laptop must not hold model or dataset files; speed and memory do not
depend on the weights. Held-out losses here are meaningless. Shared GPU with other sessions under a lock.
torch 2.5.1+cu121, transformers 4.57.6, 3 seeds, 2 untimed + 8 timed steps.

### Update methods, 2 rows x 1024 tokens, no repeats ([raw](results/laptop-rtx4050-update.jsonl))

| method | time a step vs fused torch SGD (median of 3 paired seeds, text / code) | faster in | peak memory |
| --- | --- | --- | --- |
| DSC `direct` (CUDA port) | 0.962 / 0.953 | 5 of 6 | 3.72 GB |
| DSC `in-backward` | 0.980 / 0.980 | 5 of 6 | 3.72 GB |
| LOMO 0.1.1 | 0.987 / 0.979 | 5 of 6 | 3.72 GB |
| Optimi SGD, gradient release | 0.980 / 0.989 | 5 of 6 | 3.71 GB |
| DSC `auto` (chose in-backward) | 0.989 / 0.986 | 6 of 6 | 3.72 GB |
| torch AdamW fused, fp32 | 1.021 / 1.025 | | 4.67 GB |
| DSC AdamW (`foreach=False`) | 1.039 / 1.082 | | 4.68 GB |
| Optimi AdamW, gradient release | 1.014 / 1.055 | | 4.67 GB |
| torch AdamW fused, **bf16 autocast** | **0.552 / 0.560** | 6 of 6 | 4.41 GB |

- Direct saves 4-5 % of a step against fused SGD; nothing saves peak memory at this length (the peak is the
  vocabulary logits and activations, not the gradients). Prediction 2 (direct needs more memory) failed.
- Mixed precision is worth 1.8x and is refused by `direct` and `prefix`.

### Input methods, 4 rows x 512 tokens, update fixed to fused AdamW fp32 ([raw](results/laptop-rtx4050-input.jsonl))

| data | positions encoded | all rows | `torch.unique` | DSC grouped | DSC adaptive | plain shared prefix | DSC prefix tree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary text | 100 % | 1.000 | 1.006 | 1.019 | 1.013 | 1.018 | 0.991 |
| 27 % repeated rows | 70 % | 1.000 | 0.821 | 0.782 | 0.776 | 0.867 | 0.747 |
| shared prompt 384 of 512 | 44 % | 1.000 | 1.019 | 1.023 | 1.002 | **0.534** | **0.551** |
| shared prompt 448 of 512 | 34 % | 1.000 | 0.971 | 1.000 | 0.995 | **0.454** | **0.426** |
| file revisions (12 versions) | 88 % | 1.000 | 5.46* | 0.996 | 0.992 | 6.08* | 1.004 |

Time a step relative to all rows, median of 3 paired seeds; all methods match the all-rows training loss to
<= 3e-6. *Two of three seeds were 5x slower for the two methods whose tensor shapes change every step, with the
6 GB card near full (4.7 GB peak): most likely Windows spilling GPU memory to system RAM; to be checked on the T4.

## 2. Colab Tesla T4 (16 GB) — real GPT-2 weights, WikiText-103, NumPy code, Flask revisions

Pending (queued behind another session's job).
