"""Paired training controls and incremental scoring with an optional CUDA device."""
import argparse
import copy
import gc
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch

from edits import ROOT, read_history
from dsc_core.torch_backend import ByteTransformer, TorchScorer, fit, device_for
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text


def peak_bytes():
    """Process lifetime high-water mark. Not an allocation delta."""
    try:
        import resource
        n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return n * 1024 if sys.platform.startswith("linux") else n if sys.platform == "darwin" else None
    except ImportError:
        return None


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def workload(args):
    if args.repo or args.snapshots:
        history = read_history(args.repo, args.snapshots)
        return "pinned C revisions", history["src_c/fdl4.c"][:4], history["src_c/fdli.c"][0][:528]
    # A standalone demonstration. Equal-length versions have deliberate repeats.
    text = (CORPUS / "dsc_core/model.py").read_text(encoding="utf-8").encode()
    files = [text.replace(b"256", str(n).encode()) for n in range(256, 260)]
    valid = (CORPUS / "dsc_core/scoring.py").read_text(encoding="utf-8").encode()[:528]
    return "constructed Python variants", files, valid


def timed_fit(args, device, model, files, sampling, method, seed):
    gc.collect()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result = fit(model, files, seed=seed, steps=args.steps, batch_size=args.batch_size,
                 sampling=sampling, method=method)
    sync(device)
    result["seconds"] = perf_counter() - start
    result["peak_cuda_bytes"] = (torch.cuda.max_memory_allocated(device)
                                 if device.type == "cuda" else None)
    return result


def verify_edit(model, before):
    session = TorchScorer(model)
    session.score(before)
    after = before[:91] + b"/* edited */" + before[91:]
    edited = session.score(after, "auto")
    ref = session.score(after, "full")
    diff = float(np.max(np.abs(edited.losses - ref.losses)))
    changed = int(np.count_nonzero(edited.predictions != ref.predictions))
    if diff > 1e-4 or changed:
        raise AssertionError(f"edit check failed: {diff} loss difference, {changed} predictions")
    return dict(reused=edited.reused, computed=edited.computed, max_loss_diff=diff,
                prediction_differences=changed)


def benchmark(args):
    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    label, files, valid = workload(args)
    report = dict(device=str(device), name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                  torch=torch.__version__, cuda_runtime=torch.version.cuda, threads=args.threads,
                  input=label, steps=args.steps, batch_size=args.batch_size, repeats=args.repeats,
                  process_peak_bytes_after_import=peak_bytes(), trials=[], summary={})
    torch.manual_seed(100)
    init = ByteTransformer()
    report.update(parameters=sum(p.numel() for p in init.parameters()), config=list(init.config),
                  weights_bytes=sum(p.numel() * p.element_size() for p in init.parameters()))
    # Keep just one trainable network on device per trial. Warm up AdamW and attention.
    for method in ("auto", "baseline"):
        fit(copy.deepcopy(init).to(device), files, steps=2, sampling="aligned",
            method=method, batch_size=args.batch_size)
    for sampling in ("random", "aligned"):
        rows = []
        for i in range(args.repeats):
            seed = 71 + i
            torch.manual_seed(seed)
            initial = ByteTransformer()
            row = dict(seed=seed, sampling=sampling)
            order = ("baseline", "auto") if i % 2 == 0 else ("auto", "baseline")
            for method in order:
                model = copy.deepcopy(initial).to(device)
                result = timed_fit(args, device, model, files, sampling, method, seed)
                result["validation_nll"] = TorchScorer(model).score(valid, "full").mean_loss
                if method == "auto" and i == 0:
                    result["edit_check"] = verify_edit(model, valid)
                row[method] = result
                del model
            row["loss_diff"] = abs(row["baseline"]["validation_nll"] - row["auto"]["validation_nll"])
            if row["loss_diff"] > 1e-3:
                raise AssertionError(f"validation drift exceeds 0.001 nats/byte: {row}")
            rows.append(row)
        report["trials"].extend(rows)
        normal, auto = [median(r[m]["seconds"] for r in rows) for m in ("baseline", "auto")]
        report["summary"][sampling] = dict(baseline_s=normal, auto_s=auto, ratio=normal / auto,
            max_loss_diff=max(r["loss_diff"] for r in rows),
            rows_avoided=1 - sum(r["auto"]["encoded"] for r in rows) / sum(r["auto"]["targets"] for r in rows),
            wins=sum(r["baseline"]["seconds"] > r["auto"]["seconds"] for r in rows))
    report["process_peak_bytes_end"] = peak_bytes()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--repo", type=Path)
    source.add_argument("--snapshots", type=Path)
    args = p.parse_args()
    if min(args.steps, args.threads, args.batch_size, args.repeats) <= 0:
        p.error("all counts must be positive")
    try:
        print(json.dumps(benchmark(args), allow_nan=False, indent=2))
    except ValueError as exc:
        p.error(str(exc))
