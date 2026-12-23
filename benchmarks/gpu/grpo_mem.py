"""GRPO-shaped training step: one prompt of P tokens, K completions of C tokens, loss -(advantage * log-prob).

Layouts: `separate` (K sequences of P + C tokens in one batch), `separate_mbN` (N sequences per micro-batch with
gradient accumulation; N = 1 is the memory floor of a trainer that does not share the prompt) and `shared` (dsc_core.shared_prefix: the
prompt runs once); a `_cpu` suffix keeps every tensor saved for backward in pinned CPU memory
(torch.autograd.graph.save_on_cpu: with checkpointing, the layer inputs). Optimizers from bench_gpu.make_update; `_bf16` = bfloat16 weights without an fp32 copy.
Models are built from the published Qwen2.5 configurations with random weights (memory and time do not depend on
the values; nothing is downloaded). Gradient checkpointing (non-reentrant) is on for every run.
Step time is the median of the steps after the first (the first is warm-up).
"""
import argparse
import gc
import json
import sys
import time

import torch
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2Config, Qwen2ForCausalLM

import bench_gpu as B
from dsc_core.shared_prefix import group_logprobs

# hidden, layers, heads, kv heads, intermediate (vocabulary 151,936, tied embeddings), from the Qwen2.5 cards
QWEN = {"0.5B": (896, 24, 14, 2, 4864), "1.5B": (1536, 28, 12, 2, 8960), "3B": (2048, 36, 16, 2, 11008)}


def build(size):
    hidden, layers, heads, kv, inter = QWEN[size]
    cfg = Qwen2Config(vocab_size=151936, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                      num_key_value_heads=kv, intermediate_size=inter, max_position_embeddings=32768,
                      tie_word_embeddings=True, use_sliding_window=False)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg)


def separate_logprobs(model, prompt, comps, logits_budget=1 << 25):
    """K separate sequences; vocabulary scores only for completion positions, in chunks (as `shared` does)."""
    K, C = comps.shape
    P = prompt.numel()
    seqs = torch.cat([prompt.expand(K, -1), comps], 1)[:, :-1]
    h = model.base_model(input_ids=seqs, use_cache=False).last_hidden_state[:, P - 1:]
    head = model.get_output_embeddings()
    chunk = max(1, logits_budget // (head.weight.shape[0] * K))
    piece = lambda hh, tt: torch.log_softmax(head(hh).float(), -1).gather(-1, tt[..., None])[..., 0]
    return torch.cat([checkpoint(piece, h[:, s:s + chunk], comps[:, s:s + chunk], use_reentrant=False)
                      for s in range(0, C, chunk)], 1)


def run(size, P, K, C, layout, method, steps=4, lr=1e-6):
    gc.collect(); torch.cuda.empty_cache()
    r = dict(size=size, prompt=P, group=K, completion=C, layout=layout, method=method)
    model = stack = None
    try:
        torch.manual_seed(0)
        model = build(size)
        if method.endswith("_bf16"):
            model = model.to(torch.bfloat16)
        model = model.cuda()
        model.gradient_checkpointing_enable(dict(use_reentrant=False))
        model.train()
        r["weights_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        if layout.startswith("separate_mb"):
            # The usual trainer: n sequences per micro-batch (separate_mb1 = its memory floor), gradients
            # accumulated over the K sequences, one optimizer step. Only for updates that keep gradients (fused
            # LOMO-style updates cannot accumulate).
            n = int(layout.removeprefix("separate_mb"))
            name = method.removesuffix("_bf16")
            if name not in ("torch_adamw", "torch_sgd") or K % n:
                raise ValueError("separate_mbN needs torch_adamw or torch_sgd and N dividing the group")
            opt = (torch.optim.AdamW(model.parameters(), lr=lr, fused=True) if name == "torch_adamw"
                   else torch.optim.SGD(model.parameters(), lr=lr, fused=True))

            def step(loss_fn, _tokens):
                total = 0.0
                for k in range(0, K, n):
                    loss, _ = loss_fn(model, k)
                    loss.backward()
                    total += loss.detach()
                opt.step()
                opt.zero_grad(set_to_none=True)
                return total, K * C
        else:
            step, stack = B.make_update(method.removesuffix("_bf16"), model, lr)
        fn = group_logprobs if layout.startswith("shared") else separate_logprobs
        import contextlib
        saved = (lambda: torch.autograd.graph.save_on_cpu(pin_memory=True)) if layout.endswith("_cpu") \
            else contextlib.nullcontext
        gen = torch.Generator().manual_seed(0)
        times = []
        for _ in range(steps):
            prompt = torch.randint(0, 151936, (P,), generator=gen).cuda()
            comps = torch.randint(0, 151936, (K, C), generator=gen).cuda()
            adv = torch.randn(K, generator=gen).cuda()

            def loss_fn(m, k):
                if layout.startswith("separate_mb"):  # sequences k..k+n-1; the micro-batch losses sum to the batch loss
                    n = int(layout.removeprefix("separate_mb"))
                    return -(adv[k:k + n, None] * fn(m, prompt, comps[k:k + n])).mean() * n / K, n * C
                with saved():
                    return -(adv[:, None] * fn(m, prompt, comps)).mean(), K * C
            torch.cuda.synchronize(); t0 = time.perf_counter()
            loss, _ = step(loss_fn, None)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        r["step_s"] = sorted(times[1:])[len(times[1:]) // 2]
        r["peak_bytes"] = torch.cuda.max_memory_allocated()
        r["loss"] = float(loss)
    except torch.OutOfMemoryError:
        r["oom"] = True
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        if stack is not None:
            stack.close()
        del model, stack
        gc.collect(); torch.cuda.empty_cache()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", default=["0.5B"])
    p.add_argument("--prompt", type=int, default=2048)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--completion", type=int, default=256)
    p.add_argument("--layouts", nargs="+", default=["separate", "shared"])
    p.add_argument("--methods", nargs="+", default=["torch_adamw_bf16", "adalomo_bf16", "lomo_bf16",
                                                     "dsc_stream_bf16", "dsc_stream_adafactor_bf16"])
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    B.ARGS = argparse.Namespace(batch=a.group, length=a.prompt + a.completion)
    torch.cuda.set_per_process_memory_fraction(a.fraction)
    info = dict(gpu=torch.cuda.get_device_name(), total_bytes=torch.cuda.get_device_properties(0).total_memory,
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    print(json.dumps(info), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(info) + "\n")
    for size in a.sizes:
        for layout in a.layouts:
            for m in a.methods:
                line = json.dumps(run(size, a.prompt, a.group, a.completion, layout, m))
                print("R " + line, flush=True)
                with open(a.out, "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    sys.exit(main())
