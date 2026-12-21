"""Print the published aggregates from CSV without downloading data or training."""
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def seconds(r, method):
    return median(float(r[f"{method}_{j}_s"]) for j in (1, 2, 3))


def edits(name="edits.csv"):
    rows = records(name)
    old = sum(float(r["old_s"]) for r in rows)
    n = sum(int(r["targets"]) for r in rows)
    hits = sum(int(r["correct"]) for r in rows)
    print(f"{len(rows)} edits, {n} targets, {hits / n:.2%} accuracy, {old:.4f}s original passes")
    for method in ("full", "prefix", "ends", "local", "auto"):
        if method + "_1_s" not in rows[0]:
            continue
        reused = sum(int(r.get(f"{method}_reused", 0)) for r in rows)
        wall = sum(seconds(r, method) for r in rows)
        print(f"{method:<8} {reused:>9} reused ({reused/n:.2%}), {wall:.4f}s edits, {wall+old:.4f}s both")
    wins = sum(seconds(r, "local") < seconds(r, "prefix") for r in rows)
    print(f"Local beat prefix on {wins}/{len(rows)} edits.")


def training(name):
    rows = records(name)
    print(f"\n{name}  |  sum of per-seed median seconds  |  baseline / reuse")
    for task in dict.fromkeys(r["task"] for r in rows):
        part = [r for r in rows if r["task"] == task]
        saved = sum(int(r["encoder_rows_avoided"]) for r in part) / sum(int(r["targets"]) for r in part)
        loss = sum(float(r["reuse_nll"]) for r in part) / len(part)
        print(f"{task:<20} removed {saved:6.2%}  validation {loss:.5f} nats/byte")
        for label, suffix in (("wall", ""), ("CPU", "_cpu")):
            if "baseline" + suffix + "_1_s" not in part[0]:
                continue
            pairs = [(seconds(r, "baseline" + suffix), seconds(r, "reuse" + suffix)) for r in part]
            base, reuse = map(sum, zip(*pairs))
            wins = sum(a > b for a, b in pairs)
            print(f"  {label:<5} {base:.4f} / {reuse:.4f}  {base/reuse:.3f}x  {wins}/{len(part)} wins")
    diff = max(abs(float(r["baseline_nll"]) - float(r["reuse_nll"])) for r in rows)
    print(f"Max change in held-out loss {diff:.4g}, in parameters {max(float(r['max_param_diff']) for r in rows):.4g}")


def current():
    print("DSC Core 0.2.0")
    edits("reuse.csv")
    cache = json.loads((HERE / "cache.json").read_text(encoding="utf-8"))
    print("Git review medians in seconds", cache["median_seconds"])
    q = records("quality.csv")
    for sampler in ("random", "aligned"):
        for method in ("baseline", "fast", "adaptive"):
            group = [r for r in q if r["sampler"] == sampler and r["method"] == method]
            elapsed = [float(r["hit_s"]) for r in group if r["hit_s"]]
            print(sampler, method, len(elapsed), "hits, seconds to 2.50 nats/byte",
                  round(median(elapsed), 4) if elapsed else None)
    for path in sorted(HERE.glob("transformer-cpu*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        print("PyTorch CPU", report["steps"], "steps", report["summary"])
    transfer = json.loads((HERE / "transfer.json").read_text(encoding="utf-8"))
    print("Whole file", transfer)


if __name__ == "__main__":
    current()
    print("\nArchived 0.1.0 measurements")
    edits()
    training("training.csv")
    training("training-pilot.csv")
