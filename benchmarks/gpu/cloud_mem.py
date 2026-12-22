"""Full fine-tuning memory on a cloud card with real open models: which update method fits which model.

For each model x method: load the model on the GPU (fp32 or bfloat16 weights), gradient checkpointing (non-
reentrant) and a chunked loss, then 4 steps of `--batch` x `--length` real-text tokens. Records peak memory after
loading (the load itself is excluded), median step time of the last 2 steps, loss, or OOM. One JSON line each.
Speed on a T4 is not representative for bfloat16 (no bfloat16 tensor cores); memory is.
"""
import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import bench_gpu as B

METHODS = ["torch_sgd", "torch_adamw", "torch_sgd_bf16", "torch_adamw_bf16", "lomo_bf16", "optimi_sgd_bf16",
           "optimi_adamw_bf16", "dsc_stream", "dsc_stream_bf16",
           "hf_adafactor_bf16", "adalomo_bf16", "dsc_stream_adafactor_bf16"]


def chunked_loss(model, tokens, logits=1 << 25):
    """Mean next-token loss with at most `logits` vocabulary scores alive at a time (2^25 = 128 MB in fp32):
    16-64 positions per chunk for Qwen's 151,936-word vocabulary at batch 4."""
    dev = model.get_output_embeddings().weight.device
    vocab = model.get_output_embeddings().weight.shape[0]
    chunk = max(16, logits // (vocab * tokens.shape[0]))
    x, y = tokens[:, :-1].to(dev), tokens[:, 1:].to(dev)
    h = model.base_model(input_ids=x, use_cache=False).last_hidden_state
    head = model.get_output_embeddings()
    f = lambda hh, tt: F.cross_entropy(head(hh).flatten(0, 1).float(), tt.flatten(), reduction="sum")
    total = sum(checkpoint(f, h[:, s:s + chunk], y[:, s:s + chunk], use_reentrant=False)
                for s in range(0, h.shape[1], chunk))
    return total / y.numel(), y.numel()


def run(name, method, batches, lr):
    from transformers import AutoModelForCausalLM
    gc.collect(); torch.cuda.empty_cache()
    r = dict(model=name, method=method, batch=batches[0].shape[0], length=batches[0].shape[1] - 1)
    model = stack = None
    try:
        dtype = torch.bfloat16 if method.endswith("_bf16") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa").cuda()
        model.gradient_checkpointing_enable(dict(use_reentrant=False))
        model.config.use_cache = False
        model.train()
        r["params"] = sum(p.numel() for p in model.parameters())
        r["weights_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step, stack = B.make_update(method.removesuffix("_bf16"), model, lr)
        times, losses = [], []
        for tokens in batches:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            loss, _ = step(chunked_loss, tokens)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            losses.append(float(loss))
        r.update(peak_bytes=torch.cuda.max_memory_allocated(), step_s=sorted(times[2:])[0], losses=losses)
    except torch.OutOfMemoryError:
        r.update(oom=True, peak_bytes=torch.cuda.max_memory_allocated())
    except Exception as e:  # noqa: BLE001  recorded; the next run still happens
        r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if stack is not None:
            stack.close()
        del model, stack
        gc.collect(); torch.cuda.empty_cache()
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--out", required=True)
    p.add_argument("--mirror")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--revisions", type=int, default=2)
    p.add_argument("--val-rows", type=int, default=4)
    a = p.parse_args()
    B.MIRROR = a.mirror
    B.ARGS = a
    import random
    from transformers import AutoTokenizer
    env = dict(gpu=torch.cuda.get_device_name(0), total_bytes=torch.cuda.get_device_properties(0).total_memory,
               torch=torch.__version__)
    B.log(json.dumps(env))
    for name in a.models:
        tok = AutoTokenizer.from_pretrained(name)
        text_tr, _ = B.build_data(a, tok)["text"]
        batches = B.random_batches(text_tr, 4, a.batch, a.length, random.Random(0))
        for method in a.methods:
            r = run(name, method, batches, a.lr)
            r.update(env)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            B.mirror_result(r)
            pk = "OOM" if r.get("oom") else (r.get("error") or f"{r['peak_bytes'] / 2**30:.2f} GB "
                                             f"{r['step_s']:.2f} s loss {r['losses'][-1]:.3f}")
            B.log(f"cloud {name} {method:18s} {pk}")
    B.log("DONE")


if __name__ == "__main__":
    main()
