"""Peak GPU memory of one training step, GPT-2 shapes, fp32, random weights: where does releasing gradients pay?

For each model size x tokens x (activation checkpointing on/off) and each update method, run 3 steps and record
the peak allocated memory, or OOM. Random weights and random tokens: memory does not depend on them.
Prints one JSON line per run; --mirror appends them to a log.
"""
import argparse
import gc
import json
import sys

import torch
from transformers import GPT2Config, GPT2LMHeadModel

import bench_gpu as B

SIZES = {"small": (12, 768, 12), "medium": (24, 1024, 16), "large": (36, 1280, 20), "xl": (48, 1600, 25)}
METHODS = ["torch_sgd", "dsc_inbackward", "dsc_direct", "lomo", "optimi_sgd",
           "torch_adamw", "dsc_adamw", "optimi_adamw"]


def run(size, batch, length, ckpt, method, steps=3):
    torch.cuda.empty_cache(); gc.collect()
    torch.cuda.reset_peak_memory_stats()
    model = stack = None
    r = dict(size=size, batch=batch, length=length, ckpt=ckpt, method=method)
    try:
        layers, width, heads = SIZES[size]
        cfg = GPT2Config(n_layer=layers, n_embd=width, n_head=heads, n_positions=max(1024, length))
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(0)
        model = GPT2LMHeadModel(cfg).cuda().eval()
        if ckpt:
            model.gradient_checkpointing_enable(dict(use_reentrant=False))
            model.train()  # HF only checkpoints in train mode; dropout is 0.1 then, same for every method
        r["params"] = sum(p.numel() for p in model.parameters())
        r["weights_bytes"] = torch.cuda.memory_allocated()
        step, stack = B.make_update(method, model, 1e-5)
        gen = torch.Generator().manual_seed(0)
        for _ in range(steps):
            tokens = torch.randint(0, cfg.vocab_size, (batch, length), generator=gen).cuda()
            loss, _ = step(B.plain_loss, tokens)
        torch.cuda.synchronize()
        r["loss"] = float(loss)
        r["peak_bytes"] = torch.cuda.max_memory_allocated()
    except torch.OutOfMemoryError:
        r["peak_bytes"] = None
        r["oom"] = True
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        if stack is not None:
            stack.close()
        del model, stack
        torch.cuda.empty_cache(); gc.collect()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    p.add_argument("--shapes", nargs="+", default=["1x128", "2x1024"])
    p.add_argument("--ckpt", nargs="+", type=int, default=[0, 1])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--out")
    p.add_argument("--mirror")
    a = p.parse_args()
    B.ARGS = argparse.Namespace(batch=1, length=128)
    info = dict(gpu=torch.cuda.get_device_name(), total_bytes=torch.cuda.get_device_properties(0).total_memory,
                torch=torch.__version__)
    lines = [json.dumps(info)]
    print(lines[0], flush=True)
    for size in a.sizes:
        for shape in a.shapes:
            batch, length = map(int, shape.split("x"))
            for ckpt in a.ckpt:
                for m in a.methods:
                    r = run(size, batch, length, ckpt, m)
                    line = json.dumps(r)
                    print(line, flush=True)
                    for path in filter(None, (a.out, a.mirror)):
                        with open(path, "a") as f:
                            f.write(line + "\n")


if __name__ == "__main__":
    sys.exit(main())
