"""Check stored GPT-2 trials and render a Markdown summary without PyTorch."""
import json
import math
from pathlib import Path
from statistics import median
import sys


def check(report):
    methods = ["baseline", "adaptive"]
    if (report["model"] != "openai-community/gpt2" or report["trainable_parameters"] != 124439808
            or report["dropout"] or not report["verified"] or report["repeats"] < 1
            or not {"varied", "revisions"}.issubset(report["workloads"])):
        raise ValueError("incomplete GPT-2 run")
    count = report["steps"] * report["batch_size"]
    lines = ["## Pretrained GPT-2", "",
             f'{report["device"]}, {report["steps"]} SGD updates, batch size {report["batch_size"]}, '
             f'{report["length"]} next-token targets per row, {report["repeats"]} paired seeds.',
             "", "| Data | Baseline (s) | Adaptive (s) | Paired speedup | Wins | Rows skipped |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, workload in report["workloads"].items():
        rows, summary = workload["trials"], workload["summary"]
        if len(rows) != report["repeats"] or not summary["verified"]:
            raise ValueError(f"incomplete {name} trials")
        ratios = []
        validation, training = [], []
        for index, row in enumerate(rows):
            expected = methods[::-1] if index % 2 else methods
            if row["seed"] != 71 + index or row["order"] != expected or not row["verified"]:
                raise ValueError("unexpected paired trial")
            base, candidate = (row[m] for m in methods)
            for fit in (base, candidate):
                if (fit["targets"] != count * report["length"] or fit["seconds"] <= 0
                        or len(fit["training_nll"]) != report["steps"]
                        or not all(math.isfinite(v) for v in (fit["seconds"], fit["initial_nll"],
                                                              fit["validation_nll"], *fit["training_nll"]))):
                    raise ValueError("invalid fit or target count")
            if base["encoded"] != count or not report["steps"] <= candidate["encoded"] <= count:
                raise ValueError("unexpected encoded row count")
            ratios.append(base["seconds"] / candidate["seconds"])
            validation.append(abs(base["validation_nll"] - candidate["validation_nll"]))
            training.append(max(abs(x - y) for x, y in zip(base["training_nll"], candidate["training_nll"])))
            if (max(validation[-1], training[-1], abs(base["initial_nll"] - candidate["initial_nll"])) > 1e-3
                    or row["validation_diff"] != validation[-1] or row["max_training_diff"] != training[-1]):
                raise ValueError("loss mismatch")
        values = dict(pairs=len(rows), baseline_s=median(r["baseline"]["seconds"] for r in rows),
                      adaptive_s=median(r["adaptive"]["seconds"] for r in rows),
                      wins=sum(x > 1 for x in ratios), median_paired_speedup=median(ratios),
                      max_validation_diff=max(validation), max_training_diff=max(training),
                      top1_differences=sum(r["top1_differences"] for r in rows),
                      max_token_diff=max(r["max_token_diff"] for r in rows),
                      rows_avoided=1 - sum(r["adaptive"]["encoded"] for r in rows) / (count * len(rows)))
        if any(summary[key] != value for key, value in values.items()):
            raise ValueError(f"inconsistent summary for {name}")
        lines.append(f'| {name} | {summary["baseline_s"]:.3f} | {summary["adaptive_s"]:.3f} | '
                     f'{summary["median_paired_speedup"]:.3f}× | {summary["wins"]}/{len(rows)} | '
                     f'{summary["rows_avoided"]:.1%} |')
    lines.extend(["", "Revisions are constructed variants. History, when present, uses real Git snapshots. "
                  "The checks test short-run numerical agreement. Timings are descriptive."])
    return "\n".join(lines)


if __name__ == "__main__":
    print(check(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
