"""Paired full training runs with separate torch.nn and DSC implementations."""
import argparse
import copy
import gc
import json
import math
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from transformer import sync, workload
from torch_reference import ByteReference
from dsc_core.model import WINDOW
from dsc_core.packed import packed_batches
from dsc_core.torch_backend import ByteTransformer, TorchScorer, cpu_fused_available, device_for, fit
from dsc_core.training import batches


METHODS = ("torch-loop", "torch-foreach", "torch-fused", "torch-last",
           "torch-unique", "fast-auto", "direct", "adaptive")
TOLERANCE = 1e-3


def order(i):
    # A Williams design. Each successive pair is in reverse order, and
    # every eight trials cover every position and immediate predecessor.
    shift = i // 2 % 4
    seq = [METHODS[(shift + j) % 8] for j in (0, 1, 7, 2, 6, 3, 5, 4)]
    return seq[::-1] if i % 2 else seq


def train_reference(model, files, device, method, *, steps, batch_size, seed, sampling):
    """Use the same input pipeline, with no DSC grouping or custom model ops."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, foreach=method == "torch-foreach",
                            fused=method in ("torch-fused", "torch-last", "torch-unique"))
    encoded = 0
    for x, y, _ in packed_batches(files, steps, batch_size, seed, sampling, device, grouped=False):
        opt.zero_grad(set_to_none=True)
        inverse = None
        if method == "torch-unique" and len(x) >= 16:
            rows, idx = torch.unique(x, dim=0, return_inverse=True)
            if len(rows) * 8 <= len(x) * 7:
                x, inverse = rows, idx
        logits = model(x, last_only=method in ("torch-last", "torch-unique"))
        if inverse is not None:
            logits = logits.index_select(0, inverse)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        encoded += len(x)
    opt.zero_grad(set_to_none=True)
    return dict(targets=steps * batch_size, encoded=encoded, last_batch_nll=loss.item())


def time_one(initial, files, valid, device, method, settings):
    ref = method.startswith("torch-")
    model = (ByteReference(*initial.config).copy_from_dsc(initial) if ref else copy.deepcopy(initial))
    model.to(device)
    gc.collect()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    if ref:
        r = train_reference(model, files, device, method, **settings)
    else:
        r = fit(model, files, method=method, **settings)
    sync(device)
    r["seconds"] = perf_counter() - start
    r["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    # Validate every set of weights through the same full-window scorer.
    if ref:
        common = copy.deepcopy(initial).to(device)
        with torch.no_grad():
            for source, target in model.parameter_pairs(common):
                target.copy_(source)
        model = common
    score = TorchScorer(model).score(valid, "full")
    r["validation_nll"] = float(score.mean_loss)
    if not all(math.isfinite(r[k]) for k in ("last_batch_nll", "validation_nll", "seconds")):
        raise ArithmeticError("non-finite result")
    return r


def duplicate_counts(files, settings):
    rng = np.random.default_rng(settings["seed"])
    duplicated = avoided = 0
    for x, _ in batches(files, settings["steps"], settings["batch_size"], rng, settings["sampling"]):
        n = len(set(map(bytes, x)))
        duplicated += len(x) - n
        if len(x) >= 16 and 8 * n <= 7 * len(x):
            avoided += len(x) - n
    return duplicated, avoided


def summarize(rows):
    summary = {}
    for method in METHODS:
        trials = [r["results"][method] for r in rows]
        candidates = [r["results"]["adaptive"] for r in rows]
        times = [t["seconds"] for t in trials]
        ratios = [t["seconds"] / c["seconds"] for t, c in zip(trials, candidates)]
        drift = max(abs(t["validation_nll"] - c["validation_nll"])
                    for t, c in zip(trials, candidates))
        ref_drift = max(abs(t["validation_nll"] - r["results"]["torch-loop"]["validation_nll"])
                        for t, r in zip(trials, rows))
        summary[method] = dict(
            median_s=median(times), median_validation_nll=median(t["validation_nll"] for t in trials),
            max_diff_vs_torch_loop=ref_drift, max_diff_vs_adaptive=drift,
            median_paired_speedup_of_adaptive=median(ratios),
            adaptive_wins=sum(x > 1 for x in ratios), pairs=len(rows),
            verified=max(drift, ref_drift) <= TOLERANCE)
    return summary


def benchmark(args):
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    if device.type == "cpu" and not cpu_fused_available():
        raise ValueError("This comparison requires a PyTorch build with fused CPU AdamW.")
    label, files, valid = workload(args)
    rng = np.random.default_rng(607)
    noise, noise_valid = [rng.bytes(2**20)], rng.bytes(512 + WINDOW)
    torch.manual_seed(100)
    initial = ByteTransformer()
    report = dict(torch=torch.__version__, numpy=np.__version__, device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  threads=args.threads, input=label, batch_size=args.batch_size, steps=args.steps,
                  repeats=args.repeats, tolerance=TOLERANCE, validation_targets=len(valid) - WINDOW,
                  parameters=sum(p.numel() for p in initial.parameters()), workloads={})
    for method in METHODS:
        time_one(initial, files, valid, device, method,
                 dict(steps=2, batch_size=args.batch_size, seed=100, sampling="aligned"))
    for name, corpus, holdout, sampling in (("random", files, valid, "random"),
                                            ("noise", noise, noise_valid, "random"),
                                            ("aligned", files, valid, "aligned")):
        rows = []
        for i in range(args.repeats):
            seed = 71 + i
            settings = dict(steps=args.steps, batch_size=args.batch_size, seed=seed, sampling=sampling)
            duplicates, avoided = duplicate_counts(corpus, settings)
            torch.manual_seed(seed)
            initial = ByteTransformer()
            row = dict(seed=seed, order=order(i), duplicates=duplicates, avoidable=avoided, results={})
            for method in row["order"]:
                result = time_one(initial, corpus, holdout, device, method, settings)
                saved = avoided if method in ("adaptive", "fast-auto", "torch-unique") else 0
                targets = args.steps * args.batch_size
                if result["targets"] != targets or result["encoded"] != targets - saved:
                    raise AssertionError(f"unexpected sample counts for {method}")
                row["results"][method] = result
            rows.append(row)
        summary = summarize(rows)
        total = args.steps * args.batch_size * args.repeats
        report["workloads"][name] = dict(
            trials=rows, summary=summary, targets_per_method=total,
            duplicate_fraction=sum(r["duplicates"] for r in rows) / total,
            avoided_fraction=sum(r["avoidable"] for r in rows) / total,
            verified=all(s["verified"] for s in summary.values()))
    report["verified"] = all(w["verified"] for w in report["workloads"].values())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--repo")
    source.add_argument("--snapshots")
    args = p.parse_args()
    if min(args.steps, args.repeats, args.threads, args.batch_size) < 1:
        p.error("counts must be positive")
    print(json.dumps(benchmark(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
