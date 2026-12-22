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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import GPT2Config, GPT2LMHeadModel

import bench_gpu as B

SIZES = {"small": (12, 768, 12), "medium": (24, 1024, 16), "large": (36, 1280, 20), "xl": (48, 1600, 25)}
METHODS = ["torch_sgd", "dsc_inbackward", "dsc_direct", "dsc_stream", "lomo", "optimi_sgd",
           "torch_adamw", "dsc_adamw", "optimi_adamw"]


def chunked_loss(model, tokens, chunk=256):
    """Same mean next-token loss; the vocabulary logits exist for one chunk at a time (recomputed in backward)."""
    h = model.transformer(tokens).last_hidden_state[:, :-1]
    targets = tokens[:, 1:]
    head = lambda hh, tt: F.cross_entropy(model.lm_head(hh).flatten(0, 1).float(), tt.flatten(), reduction="sum")
    total = sum(checkpoint(head, h[:, s:s + chunk], targets[:, s:s + chunk], use_reentrant=False)
                for s in range(0, h.shape[1], chunk))
    return total / targets.numel(), targets.numel()


def run(size, batch, length, ckpt, method, loss_kind="full", steps=5):
    torch.cuda.empty_cache(); gc.collect()
    torch.cuda.reset_peak_memory_stats()
    model = stack = None
    r = dict(size=size, batch=batch, length=length, ckpt=ckpt, loss_kind=loss_kind, method=method)
    try:
        layers, width, heads = SIZES[size]
        cfg = GPT2Config(n_layer=layers, n_embd=width, n_head=heads, n_positions=max(1024, length))
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(0)
        model = GPT2LMHeadModel(cfg).cuda().eval()
        if method.endswith("_bf16"):  # bfloat16 weights, no fp32 copy (Optimi adds its Kahan buffer itself)
            model = model.to(torch.bfloat16)
        if ckpt:
            model.gradient_checkpointing_enable(dict(use_reentrant=False))
            model.train()  # HF only checkpoints in train mode; dropout is 0.1 then, same for every method
        r["params"] = sum(p.numel() for p in model.parameters())
        r["weights_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()  # not the fp32 construction before a bfloat16 cast
        step, stack = B.make_update(method.removesuffix("_bf16"), model, 1e-5)
        import time
        times = []
        gen = torch.Generator().manual_seed(0)
        for _ in range(steps):
            tokens = torch.randint(0, cfg.vocab_size, (batch, length), generator=gen).cuda()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            loss, _ = step(B.plain_loss if loss_kind == "full" else chunked_loss, tokens)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        r["step_s"] = sorted(times[2:])[len(times[2:]) // 2]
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
    p.add_argument("--losses", nargs="+", default=["full", "chunked"])
    p.add_argument("--fraction", type=float, default=1.0,
                   help="cap the allocator at this share of the card: Windows otherwise spills into system RAM")
    p.add_argument("--out")
    p.add_argument("--mirror")
    a = p.parse_args()
    B.ARGS = argparse.Namespace(batch=1, length=128)
    torch.cuda.set_per_process_memory_fraction(a.fraction)
    info = dict(gpu=torch.cuda.get_device_name(), total_bytes=torch.cuda.get_device_properties(0).total_memory,
                torch=torch.__version__)
    lines = [json.dumps(info)]
    print(lines[0], flush=True)
    for size in a.sizes:
        for shape in a.shapes:
            batch, length = map(int, shape.split("x"))
            for ckpt in a.ckpt:
              for kind in a.losses:
                for m in a.methods:
                    r = run(size, batch, length, ckpt, m, kind)
                    line = json.dumps(r)
                    print(line, flush=True)
                    for path in filter(None, (a.out, a.mirror)):
                        with open(path, "a") as f:
                            f.write(line + "\n")


if __name__ == "__main__":
    sys.exit(main())
