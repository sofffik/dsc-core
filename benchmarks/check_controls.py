"""Recompute winning pairs and loss checks from raw timings. No PyTorch needed."""
import json
import math
from pathlib import Path
from statistics import median
import sys


def check(report):
    if not report["verified"] or set(report["workloads"]) != {"random", "noise", "aligned"}:
        raise ValueError("incomplete or unverified comparison")
    methods = {"torch-loop", "torch-foreach", "torch-fused", "torch-last", "torch-unique",
               "fast-auto", "direct", "adaptive"}
    lines = ["## Training comparison", "",
             f'{report["device"]}, {report["input"]}, {report["steps"]} steps, '
             f'batch {report["batch_size"]}, {report["repeats"]} matched seeds per method.',
             "", "The paired ratio is the control time divided by the adaptive time. "
             "Values above one favour adaptive. Short CI runs check correctness only.", ""]
    for name, data in report["workloads"].items():
        rows = data["trials"]
        if (not data["verified"] or set(data["summary"]) != methods or
                [t["seed"] for t in rows] != list(range(71, 71 + report["repeats"]))):
            raise ValueError(f"incomplete trials for {name}")
        lines.extend([f"### {name}", "", "| Method | Median seconds | Paired ratio | Adaptive wins |",
                      "| --- | ---: | ---: | ---: |"])
        for method, stats in data["summary"].items():
            times, ratios, gaps = [], [], []
            for row in rows:
                results = row["results"]
                trial = results[method]
                if set(results) != methods or list(results) != row["order"]:
                    raise ValueError("inconsistent method list")
                targets = report["steps"] * report["batch_size"]
                saved = row["avoidable"] if method in {"torch-unique", "fast-auto", "adaptive"} else 0
                if trial["targets"] != targets or trial["encoded"] != targets - saved:
                    raise ValueError("inconsistent training counts")
                for key in ("seconds", "last_batch_nll", "validation_nll"):
                    if not math.isfinite(trial[key]) or trial["seconds"] <= 0:
                        raise ValueError(f"invalid {key}")
                gaps.extend(abs(trial["validation_nll"] - results[m]["validation_nll"])
                            for m in ("torch-loop", "adaptive"))
                times.append(trial["seconds"])
                ratios.append(trial["seconds"] / results["adaptive"]["seconds"])
            wins = sum(v > 1 for v in ratios)
            if (not stats["verified"] or max(gaps) > 0.001 or len(times) != stats["pairs"]
                    or median(times) != stats["median_s"] or wins != stats["adaptive_wins"]
                    or median(ratios) != stats["median_paired_speedup_of_adaptive"]):
                raise ValueError(f"incorrect summary for {name}, {method}")
            pair = f"{median(ratios):.3f}× | {wins}/{len(times)}" if method != "adaptive" else "— | —"
            lines.append(f"| {method} | {median(times):.4f} | {pair} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(check(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
