"""Validate matched GPT-2 training trials and summarize speed without PyTorch."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median

MODES = ["torch", "v050", "fast"]
DIRECT_MODES = ["torch", "v060", "direct"]
PROTOCOL = dict(revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
                old_wheel_sha256="a06fac4b0f593ead1ce4f07c197174fb4a8f101d7e3aed6078616454922c057e",
                batch_size=8, length=16, validation_targets=256, validation_file="src_c/ggufq.c",
                optimizer="SGD", lr=5e-5, dtype="float32", dropout=False, target_delta=0.08)
DIRECT_PROTOCOL = dict(PROTOCOL, device="cpu",
                       old_wheel_sha256="705dd79b016251ab905c8c264551217668fa39db41149829f9430471f14b963e")


def modes_for(report):
    # The original 0.6.0 reports predate the explicit control field.
    control = report.get("control", "release")
    if control == "direct":
        if type(report.get("private_weights")) is not bool:
            raise ValueError("specify how checkpoint weights were prepared")
        return DIRECT_MODES
    if control == "release" and "private_weights" not in report:
        return MODES
    raise ValueError("unknown speed control")


def integer(n, minimum=1):
    return type(n) is int and n >= minimum


def number(n):
    return type(n) in (int, float) and math.isfinite(n) and n >= 0


def audit_fit(fit, mode, steps, target, cuda):
    """Validate each segment, returning the first hit including all checks so far."""
    if (len(fit["points"]) != steps // 2 or len(fit["training_nll"]) != steps
            or not all(number(x) for x in (fit["initial_nll"], fit["planning_s"], *fit["training_nll"]))
            or (fit["peak_rss_bytes"] is not None and not integer(fit["peak_rss_bytes"]))
            or not (integer(fit["peak_cuda_bytes"]) if cuda else fit["peak_cuda_bytes"] is None)
            or (mode != "torch" and not (integer(fit["top1_changes"], 0) and fit["top1_changes"] <= 256))):
        raise ValueError("invalid fit, loss, memory or prediction count")
    train, checks, encoded = fit["planning_s"], 0, 0
    hit = None
    for step, point in zip(range(2, steps + 1, 2), fit["points"], strict=True):
        if (point["step"] != step or not number(point["train_s"]) or point["train_s"] <= train
                or not number(point["validation_s"]) or not point["validation_s"]
                or not number(point["validation_nll"]) or not integer(point["encoded"])
                or not 2 <= point["encoded"] - encoded <= 16
                or (mode == "torch" and point["encoded"] != step * 8)):
            raise ValueError("invalid checkpoint timing, loss or row count")
        train, encoded = point["train_s"], point["encoded"]
        checks += point["validation_s"]
        if hit is None and point["validation_nll"] <= target:
            hit = train + checks
    return hit


def losses(fit):
    return [*fit["training_nll"], *(p["validation_nll"] for p in fit["points"])]


def peak(fits, key):
    values = [f[key] for f in fits]
    if any(x is None for x in values):
        if not all(x is None for x in values):
            raise ValueError("incomplete memory data")
        return None
    return max(values) / 2**20


def summarize(report):
    """Return validated per-workload medians, maximum memory and paired comparisons."""
    modes = modes_for(report)
    _, previous, candidate = modes
    protocol = DIRECT_PROTOCOL if candidate == "direct" else PROTOCOL
    repeats, offsets = report["repeats"], report["validation_offsets"]
    if (any(report.get(k) != v for k, v in protocol.items()) or report["dropout"] is not False
            or not integer(repeats) or repeats % 3 or not integer(report["threads"])
            or report["device"] not in ("cpu", "cuda") or len(offsets) != 16
            or not all(integer(x, 0) and x % 17 == 0 for x in offsets)
            or offsets != sorted(set(offsets)) or set(report["workloads"]) != {"varied", "history"}):
        raise ValueError("inconsistent experiment protocol")
    output = {}
    for name, steps in (("varied", 4), ("history", 8)):
        work = report["workloads"][name]
        trials, size = work["trials"], work["full_batches"]
        if len(trials) != repeats or work["steps"] != steps or not integer(size, steps):
            raise ValueError("invalid sample counts")
        hits = {mode: [] for mode in modes}
        gaps = dict.fromkeys(modes, 0)
        for i, row in enumerate(trials):
            seed = 301 + i
            order = modes if i % 6 < 3 else modes[::-1]
            j = i % 3
            if (row["seed"] != seed or row["first"] != random.Random(seed).randrange(size - steps + 1)
                    or row["order"] != order[j:] + order[:j]
                    or not all(isinstance(row.get(m), dict) for m in modes)):
                raise ValueError("missing or mismatched trial")
            ref = row["torch"]
            if not number(ref["initial_nll"]):
                raise ValueError("invalid initial validation loss")
            target = ref["initial_nll"] - report["target_delta"]
            for mode in modes:
                fit = row[mode]
                hit = audit_fit(fit, mode, steps, target, report["device"] == "cuda")
                if hit is not None:
                    hits[mode].append(hit)
                gap = max(abs(x - y) for x, y in zip(losses(fit), losses(ref), strict=True))
                if gap > 0.001 or abs(fit["initial_nll"] - ref["initial_nll"]) > 1e-6:
                    raise ValueError("loss differs from PyTorch")
                gaps[mode] = max(gaps[mode], gap)
            if any(a["encoded"] != b["encoded"] for a, b in
                   zip(row[previous]["points"], row[candidate]["points"], strict=True)):
                raise ValueError("DSC row counts disagree")

        complete = all(len(t) == repeats for t in hits.values())
        summary = output[name] = {}
        for mode in modes:
            fits = [r[mode] for r in trials]
            final = [f["points"][-1] for f in fits]
            seconds = median(p["train_s"] for p in final)
            summary[mode] = dict(train_s=seconds, tokens_per_s=steps * 8 * 16 / seconds,
                                 peak_rss_mib=peak(fits, "peak_rss_bytes"),
                                 peak_cuda_mib=peak(fits, "peak_cuda_bytes"),
                                 hits=len(hits[mode]), target_s=median(hits[mode]) if complete else None,
                                 encoded=sum(p["encoded"] for p in final), max_loss_gap=gaps[mode],
                                 top1_changes=sum(f.get("top1_changes", 0) for f in fits))
        for mode in modes[:-1]:
            wins = sum(row[candidate]["points"][-1]["train_s"] < row[mode]["points"][-1]["train_s"]
                       for row in trials)
            ratio = summary[mode]["train_s"] / summary[candidate]["train_s"]
            summary["vs_" + mode] = dict(wins=wins, speedup=ratio)
    return output


def check(report):
    results = summarize(report)
    modes = modes_for(report)
    candidate = modes[-1]
    n = report["repeats"]
    title = "## GPT-2 training speed"
    if candidate == "direct":
        title += (" with a timed weight copy for all methods" if report["private_weights"]
                  else " with the original checkpoint storage")
    lines = [title, "",
             "Times are medians. Memory is the largest process or CUDA allocation peak across fits. "
             "Time to target includes validation and is shown only for complete workloads.", "",
             "| Data | Method | Train s | Tokens/s | RSS MiB | CUDA MiB | Encoded | Hits | Target s | "
             "Max loss gap | Top-1 changes |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, summary in results.items():
        for mode in modes:
            s = summary[mode]
            rss, gpu, target = (f"{s[k]:.3f}" if s[k] is not None else "—"
                                for k in ("peak_rss_mib", "peak_cuda_mib", "target_s"))
            lines.append(f"| {name} | {mode} | {s['train_s']:.3f} | {s['tokens_per_s']:.2f} | {rss} | {gpu} | "
                         f"{s['encoded']} | {s['hits']}/{n} | {target} | {s['max_loss_gap']:.6g} | "
                         f"{s['top1_changes']}/{256*n} |")
    lines += ["", f"| Data | Reference | Median reference time / median {candidate} time | "
              f"{candidate.capitalize()} wins |",
              "| --- | --- | ---: | ---: |"]
    for name, summary in results.items():
        for mode in modes[:-1]:
            c = summary["vs_" + mode]
            lines.append(f"| {name} | {mode} | {c['speedup']:.3f}× | {c['wins']}/{n} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(check(json.loads(args.report.read_text(encoding="utf-8"))))
