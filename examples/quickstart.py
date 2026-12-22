# Train a tiny random GPT-2 (no download) with DSC Core on CUDA or CPU.
# "in-backward" applies plain SGD to each parameter during the backward pass.
# "adaptive" encodes repeated rows once while every row keeps its own targets.
from pathlib import Path
import sys

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout
from dsc_core.causal import causal_loss_stats
from dsc_core.sgd import sgd_step

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
config = GPT2Config(vocab_size=257, n_positions=128, n_embd=64, n_layer=2, n_head=4)
config._attn_implementation = "sdpa"
model = GPT2LMHeadModel(config).to(device).eval()  # eval: no dropout, gradients still flow

batches = []
for _ in range(4):
    rows = torch.randint(257, (4, 65))  # 64 inputs and the following target
    batches.append(rows.repeat(2, 1))   # 8 rows, the second half repeats the first

print(f"device: {device}")
with sgd_step(model, 1e-3, "in-backward") as step:
    for i, tokens in enumerate(batches, 1):  # tokens stay on the CPU
        loss, encoded, positions = causal_loss_stats(model, tokens, "adaptive")
        step(loss)
        print(f"step {i}: loss {loss.item():.4f}, rows encoded {encoded}/{len(tokens)}, "
              f"positions {positions}/{tokens[:, 1:].numel()}")
