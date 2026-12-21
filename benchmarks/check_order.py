"""Audit raw GPT-2 order and scan reports using only the standard library."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import median


def count(data, key, minimum=1):
    value = data.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {key}")
    return value


def check_scan(workload):
    files = count(workload, "files")
    counts = workload["counts"]
    if [c["length"] for c in counts] != [16, 64, 128, 256, 512]:
        raise ValueError("incomplete scan")
    for c in counts:
        rows, width = count(c, "rows"), c["length"]
        targets = count(c, "targets")
        # At most one short final row per file.
        if targets != counts[0]["targets"] or not 0 <= rows * width - targets <= files * (width - 1):
            raise ValueError("inconsistent scan coverage")
        for before, after in (("ordered", "auto"), ("shuffled", "shuffled_auto")):
            if not math.ceil(rows / 8) <= count(c, after) <= count(c, before) <= rows:
                raise ValueError("invalid scan encoding counts")


def check_pair(pair, seed, steps, full_batches, device):
    modes = ["ordered", "auto"]
    start = random.Random(seed).randrange(full_batches - steps + 1)
    if (pair["seed"] != seed or pair["steps"] != steps or pair["first_batch"] != start
            or pair["order"] != (modes if seed % 2 else modes[::-1])
            or not all(isinstance(pair.get(m), dict) for m in modes)):
        raise ValueError("missing or mismatched paired fit")
    a, b = (pair[m] for m in modes)
    for fit in (a, b):
        values = (fit["seconds"], fit["initial_nll"], fit["validation_nll"], *fit["training_nll"])
        if (count(fit, "targets") != steps * 8 * 16 or len(fit["training_nll"]) != steps
                or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                or fit["seconds"] == 0):
            raise ValueError("invalid timing, loss or supervision")
    if (not steps <= count(b, "encoded") <= count(a, "encoded") <= steps * 8
            or count(pair, "top1_differences", 0) > 256
            or abs(a["initial_nll"] - b["initial_nll"]) > 1e-6):
        raise ValueError("inconsistent count or initial checkpoint")
    # A strict gain can change SGD order and therefore the learned parameters.
    if device == "cpu" and a["encoded"] == b["encoded"]:
        losses = [(*fit["training_nll"], fit["validation_nll"]) for fit in (a, b)]
        if pair["top1_differences"] or any(abs(x - y) > 1e-6 for x, y in zip(*losses)):
            raise ValueError("CPU outputs changed with identical batch order")


def check(report, scan):
    if (report["model"] != "openai-community/gpt2" or report["trainable_parameters"] != 124439808
            or report["dropout"] is not False or report["device"] not in ("cpu", "cuda")
            or report["length"] != 16 or report["validation_targets"] != 256
            or len(set(report["validation_offsets"])) != 16
            or count(report, "lookahead") != count(scan, "lookahead")
            or any(r["method"] != "adaptive" or r["batch_size"] != 8
                   or set(r["workloads"]) != {"history", "varied"} for r in (report, scan))):
        raise ValueError("inconsistent GPT-2 order protocol")
    lines = ["## GPT-2 batch order", "",
             "Times and final losses are medians. Encodings and top-1 differences are totals.", "",
             "| Data | Ordered s | Auto s | Auto wins | Encoded ordered / auto | "
             "Validation NLL ordered / auto | Max paired gap | Top-1 differences |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, steps in (("history", 8), ("varied", 4)):
        check_scan(scan["workloads"][name])
        work = report["workloads"][name]
        pairs = work["trials"]
        if len(pairs) != count(report, "repeats"):
            raise ValueError("missing or extra trials")
        for seed, pair in enumerate(pairs, 271):
            check_pair(pair, seed, steps, count(work, "full_batches"), report["device"])
        ordered, auto = ([p[m] for p in pairs] for m in ("ordered", "auto"))
        wins = sum(b["seconds"] < a["seconds"] for a, b in zip(ordered, auto))
        gap = max(abs(a["validation_nll"] - b["validation_nll"]) for a, b in zip(ordered, auto))
        times = [median(f["seconds"] for f in fits) for fits in (ordered, auto)]
        rows = [sum(f["encoded"] for f in fits) for fits in (ordered, auto)]
        losses = [median(f["validation_nll"] for f in fits) for fits in (ordered, auto)]
        changes = sum(p["top1_differences"] for p in pairs)
        lines.append(f"| {name} | {times[0]:.3f} | {times[1]:.3f} | {wins}/{len(pairs)} | "
                     f"{rows[0]} / {rows[1]} | {losses[0]:.6f} / {losses[1]:.6f} | "
                     f"{gap:.6g} | {changes} / {256 * len(pairs)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=Path)
    parser.add_argument("scan", type=Path)
    args = parser.parse_args()
    print(check(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.order, args.scan))))
