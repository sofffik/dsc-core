# One GRPO-style update for a Hugging Face decoder (a tiny random Qwen2 here: no download).
# The prompt runs once for all completions, and every weight is updated during the backward pass
# (plain SGD, guarded SGD or Adafactor) without storing a single weight gradient.
from pathlib import Path
import sys

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout
from dsc_core.shared_prefix import group_logprobs
from dsc_core.stream import Adafactor, stream_step

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
config = Qwen2Config(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
config._attn_implementation = "sdpa"
model = Qwen2ForCausalLM(config).to(device, torch.bfloat16)  # bf16 weights, no fp32 copy
model.gradient_checkpointing_enable(dict(use_reentrant=False))
model.train()

prompt = torch.randint(1000, (256,), device=device)          # one prompt ...
completions = torch.randint(1000, (8, 64), device=device)    # ... and 8 sampled completions
advantages = torch.randn(8, device=device)                   # from your reward model

optimizer = Adafactor()  # keep it across steps; SGD(max_change=3e-5) for guarded SGD, omit for plain SGD
with stream_step(model, lr=1e-3, optimizer=optimizer) as step:
    for i in range(3):
        logp = group_logprobs(model, prompt, completions)    # (8, 64), as 8 separate sequences
        loss = -(advantages[:, None] * logp).mean()
        step(loss)                                           # backward + update, streamed
        print(f"step {i + 1}: loss {loss.item():+.4f}")
