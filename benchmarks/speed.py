"""Paired Transformer timings for the final-query kernel and context reuse.

One seed supplies identical starting weights and sampled targets to the four
methods within a sampler. Ratios above one favour the first named method.
JSON is retained even when validation drift exceeds 0.001 nats per byte.
"""
import argparse
import copy
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

import torch

# Also support the notebook's temporary source tree without an installation.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer import peak_bytes, sync, timed_fit, workload
from dsc_core.model import WINDOW
from dsc_core.torch_backend import ByteTransformer, TorchScorer, device_for, fit


METHODS = ("baseline", "auto", "fast", "fast-auto")
COMPARISONS = (("fast-auto", "baseline"), ("fast-auto", "auto"),
               ("fast-auto", "fast"), ("fast", "baseline"), ("auto", "baseline"))
TOLERANCE = 1e-3


def order(index, repeats=4):
    # Every four seeds balance position and immediate predecessor. If there
    # are two more seeds, use reversed orders for that pair.
    if repeats % 4 == 2 and index == repeats - 1:
        index += 1
    return [METHODS[(index + j) % 4] for j in (0, 1, 3, 2)]


def run_method(args, device, initial, files, valid, sampling, method, seed):
    model = copy.deepcopy(initial).to(device)
    result = dict(seconds=None, peak_cuda_bytes=None, targets=None, encoded=None,
                  last_batch_nll=None, validation_nll=None)
    try:
        # Includes optimizer setup, batch construction, transfers and training.
        # The synchronized timer and peak allocation end before validation.
        result.update(timed_fit(args, device, model, files, sampling, method, seed))
        result["validation_nll"] = TorchScorer(model).score(valid, "full").mean_loss
    except ArithmeticError as exc:
        result["error"] = str(exc)
    for key in ("last_batch_nll", "validation_nll", "seconds"):
        if result[key] is not None and not isfinite(result[key]):
            result[key] = None
    result["finite"] = all(result[k] is not None for k in ("last_batch_nll", "validation_nll"))
    return result


def verify(row):
    baseline = row["baseline"]
    for method in METHODS:
        trial = row[method]
        diff = None
        if trial["finite"] and baseline["finite"]:
            diff = abs(trial["validation_nll"] - baseline["validation_nll"])
        trial["loss_diff"] = diff
        trial["verified"] = diff is not None and diff <= TOLERANCE


def summarize(rows):
    methods, comparisons = {}, {}
    for name in METHODS:
        runs = [r[name] for r in rows]
        timed = all(r["seconds"] is not None and r["seconds"] > 0 for r in runs)
        peaks = [r["peak_cuda_bytes"] for r in runs if r["peak_cuda_bytes"] is not None]
        finite = all(r["finite"] for r in runs)
        diffs = [r["loss_diff"] for r in runs]
        targets = sum(r["targets"] for r in runs) if timed else None
        encoded = sum(r["encoded"] for r in runs) if timed else None
        methods[name] = dict(
            median_s=median(r["seconds"] for r in runs) if timed else None,
            peak_cuda_bytes=max(peaks, default=None), targets=targets, encoded=encoded,
            rows_avoided=1 - encoded / targets if targets else None,
            median_validation_nll=median(r["validation_nll"] for r in runs) if finite else None,
            max_loss_diff=max(diffs) if None not in diffs else None,
            finite=finite, verified=timed and all(r["verified"] for r in runs))
    for candidate, control in COMPARISONS:
        a, b = methods[candidate], methods[control]
        ratios = [r[control]["seconds"] / r[candidate]["seconds"] for r in rows
                  if r[candidate]["seconds"] and r[control]["seconds"]]
        drift = (max(abs(r[candidate]["validation_nll"] - r[control]["validation_nll"])
                     for r in rows) if a["finite"] and b["finite"] else None)
        comparisons[f"{candidate}_vs_{control}"] = dict(
            ratio=b["median_s"] / a["median_s"] if a["median_s"] and b["median_s"] else None,
            median_paired_ratio=median(ratios) if ratios else None,
            wins=sum(x > 1 for x in ratios), pairs=len(ratios),
            max_loss_diff=drift,
            verified=a["verified"] and b["verified"] and drift <= TOLERANCE)
    return dict(methods=methods, comparisons=comparisons,
                finite=all(m["finite"] for m in methods.values()),
                verified=all(c["verified"] for c in comparisons.values()))


def benchmark(args):
    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    label, files, valid = workload(args)
    torch.manual_seed(100)
    init = ByteTransformer()
    report = dict(
        device=str(device), name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch=torch.__version__, cuda_runtime=torch.version.cuda, threads=args.threads,
        input=label, validation_targets=len(valid) - WINDOW, steps=args.steps,
        batch_size=args.batch_size, repeats=args.repeats, tolerance=TOLERANCE,
        config=list(init.config), parameters=sum(p.numel() for p in init.parameters()),
        weights_bytes=sum(p.numel() * p.element_size() for p in init.parameters()),
        process_peak_bytes_after_import=peak_bytes(), trials=[], summary={})
    for method in METHODS:
        fit(copy.deepcopy(init).to(device), files, steps=2, batch_size=args.batch_size,
            method=method, sampling="aligned")
    sync(device)
    for sampling in ("random", "aligned"):
        rows = []
        for index in range(args.repeats):
            seed = 71 + index
            torch.manual_seed(seed)
            initial = ByteTransformer()
            row = dict(seed=seed, sampling=sampling, order=order(index, args.repeats))
            for method in row["order"]:
                row[method] = run_method(args, device, initial, files, valid, sampling, method, seed)
            verify(row)
            rows.append(row)
        report["trials"].extend(rows)
        report["summary"][sampling] = summarize(rows)
    for flag in ("finite", "verified"):
        report[flag] = all(s[flag] for s in report["summary"].values())
    report["process_peak_bytes_end"] = peak_bytes()
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--repeats", type=int, default=4, help="paired seeds, balanced in blocks of four")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=1)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--repo", type=Path)
    source.add_argument("--snapshots", type=Path)
    args = p.parse_args(argv)
    if min(args.threads, args.steps, args.repeats, args.batch_size) <= 0:
        p.error("all counts must be positive")
    try:
        report = benchmark(args)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
