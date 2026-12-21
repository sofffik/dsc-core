"""Time to a fixed validation improvement on a pretrained causal language model."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import GPT2TokenizerFast

from gpt2 import (MODEL, REVISION, FILES, causal_loss, checkpoint, load, read_history,
                  sync, token_batches, validate)


def heldout(ids, excluded, length=16, rows=16):
    """Spread nonoverlapping evaluation rows across the file, excluding training inputs."""
    width = length + 1
    candidates = []
    seen = set()
    for offset in range(0, len(ids) - length, width):
        key = tuple(ids[offset:offset + length])
        if key not in excluded and key not in seen:
            candidates.append(offset)
            seen.add(key)
    if len(candidates) < rows:
        raise ValueError("too few distinct held-out windows")
    offsets = [candidates[i] for i in np.linspace(0, len(candidates) - 1, rows, dtype=int)]
    values = [ids[i:i + width] for i in offsets]
    excluded.update(tuple(row[:-1]) for row in values)
    return torch.tensor(values, dtype=torch.long), offsets


def mean_loss(model, data):
    chunks = [validate(model, batch)[0] for batch in data.split(4)]
    value = torch.cat(chunks).double().mean().item()
    if not math.isfinite(value):
        raise ArithmeticError("non-finite held-out loss")
    return value


def train(args, device, batches, valid, test, method, target):
    gc.collect()
    model = load(args.model_dir, device)
    initial = mean_loss(model, valid)
    sync(device)
    start = perf_counter()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, foreach=False)
    encoded = 0
    train_s = 0.0
    elapsed_s = 0.0
    points = []
    test_step = None
    for step, batch in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        loss, rows = causal_loss(model, batch, method)
        loss.backward()
        opt.step()
        encoded += rows
        if step % args.interval:
            continue
        opt.zero_grad(set_to_none=True)
        sync(device)
        train_s += perf_counter() - start
        last_train = loss.item()
        if not math.isfinite(last_train):
            raise ArithmeticError("non-finite training loss")
        score = mean_loss(model, valid)
        sync(device)
        elapsed_s += perf_counter() - start
        points.append(dict(step=step, train_s=train_s, elapsed_s=elapsed_s, validation_nll=score,
                           encoded=encoded, targets=step * args.batch_size * args.length,
                           last_train_nll=last_train))
        # Test the first qualifying checkpoint without charging that extra
        # audit to later points. Never use the test loss to select the step.
        if test_step is None and (score <= target or step == len(batches)):
            test_step = step
            test_nll = mean_loss(model, test)
            sync(device)
        start = perf_counter()
    return dict(initial_nll=initial, points=points, test_step=test_step, test_nll=test_nll)


def benchmark(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    checkpoint(args.model_dir, args.download)
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(args.model_dir / "tokenizer.json"))
    history = read_history(args.repo, args.snapshots)

    def encode(blob):
        return tokenizer.encode(blob.decode("utf-8", "replace"), add_special_tokens=False, verbose=False)

    files = [encode(b) for b in history["src_c/fdl4.c"][:4]]
    excluded = {tuple(ids[i:i + args.length]) for ids in files for i in range(len(ids) - args.length)}
    valid, valid_offsets = heldout(encode(history["src_c/fdli.c"][0]), excluded, args.length)
    test, test_offsets = heldout(encode(history["src_c/ggufq.c"][0]), excluded, args.length)

    def batches(seed, count):
        return [torch.from_numpy(x) for x in token_batches(
            files, lambda x: x, "revisions", batch_size=args.batch_size, length=args.length,
            steps=count, seed=seed)]

    # Lock the target once before either method updates the pretrained weights.
    initial_model = load(args.model_dir, device)
    initial = mean_loss(initial_model, valid)
    initial_test = mean_loss(initial_model, test)
    del initial_model
    target = initial - args.delta
    report = dict(model=MODEL, revision=REVISION, hashes=FILES, trainable_parameters=124439808,
                  device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                  dtype="float32", threads=1, optimizer="SGD", lr=args.lr, dropout=False,
                  batch_size=args.batch_size, length=args.length, steps=args.steps,
                  repeats=args.repeats, interval=args.interval, delta=args.delta,
                  initial_nll=initial, target_nll=target, initial_test_nll=initial_test,
                  validation_targets=len(valid) * args.length, test_targets=len(test) * args.length,
                  validation_file="src_c/fdli.c", validation_offsets=valid_offsets,
                  test_file="src_c/ggufq.c", test_offsets=test_offsets, trials=[])
    print("initial", initial, "target", target, "test", initial_test, file=sys.stderr, flush=True)
    for method in ("baseline", "adaptive"):
        train(args, device, batches(100, args.interval), valid, test, method, target)
    for i in range(args.repeats):
        order = ["baseline", "adaptive"] if i % 2 == 0 else ["adaptive", "baseline"]
        row = dict(seed=171 + i, order=order)
        data = batches(row["seed"], args.steps)
        for method in order:
            result = train(args, device, data, valid, test, method, target)
            row[method] = result
            print(row["seed"], method, [(p["step"], round(p["validation_nll"], 6),
                  round(p["elapsed_s"], 3)) for p in result["points"]],
                  "test", result["test_nll"], file=sys.stderr, flush=True)
        report["trials"].append(row)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshots", type=Path)
    source.add_argument("--repo", type=Path)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--interval", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=5e-5)
    args = p.parse_args()
    if (min(args.interval, args.steps, args.batch_size, args.length, args.repeats) < 1
            or args.steps % args.interval or args.length > 1024):
        p.error("use positive counts, a context up to 1024 and a whole number of intervals")
    if not all(math.isfinite(x) and x > 0 for x in (args.delta, args.lr)):
        p.error("lr and delta must be finite and positive")
    report = benchmark(args)
    from check_target import summarize
    report["summary"] = summarize(report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
