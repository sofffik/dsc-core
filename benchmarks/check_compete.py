"""Audit paired CPU GPT-2 runs against PyTorch, LOMO and Optimi using only Python."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


PROTOCOL = dict(revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
                trainable_parameters=124439808, device="cpu", dtype="float32",
                trials=2, batch_size=8, length=16, shared_prefix=12, threads=4,
                seed=807, lr=5e-5, private_weights=True, test_file="dsc_core/cli.py",
                test_targets=128, lomo_optim="0.1.1", torch_optimi="0.3.4")
MODES = ["torch", "lomo", "optimi", "blocks", "direct", "prefix"]
ARMS = {"unique": MODES, "shared": MODES + ["torch_prefix", "lomo_prefix", "optimi_prefix"]}
# SHA256 of little-endian train and test IDs, and the expected position count.
# Count distinct prefixes per batch and depth on shared inputs. The unique
# control stays on the ordinary, uncompressed path.
DATA = {
    2: {
        "unique": ("0892420ff8de015752e5e69d3a37734691dc0e3de7c2040dee054dd5f23cc8d4", 256),
        "shared": ("a3b07b7196776444b452f64e0daadacc48a3f5c047b7b28264c257b881213091", 85),
    },
    6: {
        "unique": ("86452f092b58cd8ba4c4c2b09d2932b0111f4481b695be398d2d486969ce83ed", 768),
        "shared": ("e72bdc60866994089b3470ac7b65d97929b9b321f6fc6948ca42493dff1cadfa", 257),
    },
}


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def audit(run, ref, arm, steps, positions):
    losses = run["training_nll"]
    changes, rss = run["top1_changes"], run["peak_rss_bytes"]
    if (not isinstance(losses, list) or len(losses) != steps or not all(map(number, losses))
            or not number(run["test_nll"]) or not number(run["seconds"]) or not run["seconds"]
            or type(rss) is not int or rss <= 0 or type(changes) is not int or not 0 <= changes <= 128
            or type(run["encoded_positions"]) is not int or run["encoded_positions"] != positions
            or not number(run["max_token_diff"])
            or (arm == "torch" and (changes or run["max_token_diff"]))):
        raise ValueError(f"invalid loss, timing, memory or count for {arm}")
    train = max(abs(x - y) for x, y in zip(losses, ref["training_nll"], strict=True))
    test = abs(run["test_nll"] - ref["test_nll"])
    if (max(train, test) > 1e-3 or not number(run["max_training_diff"])
            or not number(run["test_diff"]) or run["max_training_diff"] != train
            or run["test_diff"] != test or test > run["max_token_diff"] + 1e-12):
        raise ValueError(f"unexpected loss gap against PyTorch for {arm}")


def workload(work, name, steps):
    trials, arms = work["trials"], ARMS[name]
    digest, positions = DATA[steps][name]
    if (work["data_sha256"] != digest or len(trials) != 2
            or work["median_s"].keys() != set(arms)):
        raise ValueError(f"invalid {name} workload")
    targets = steps * 8 * 16
    for trial, order in zip(trials, (arms, arms[::-1]), strict=True):
        runs = trial["runs"]
        if trial["order"] != order or runs.keys() != set(arms):
            raise ValueError(f"inconsistent order or missing arm for {name}")
        for arm in arms:
            count = positions if arm.endswith("prefix") else targets
            audit(runs[arm], runs["torch"], arm, steps, count)
    result = {}
    for arm in arms:
        fits = [t["runs"][arm] for t in trials]
        seconds = median(f["seconds"] for f in fits)
        if (not number(work["median_s"][arm]) or work["median_s"][arm] != seconds
                or not math.isfinite(targets / seconds)):
            raise ValueError(f"invalid median or throughput for {arm}")
        result[arm] = dict(seconds=seconds, tokens_per_s=targets / seconds,
                           encoded_positions=fits[0]["encoded_positions"],
                           peak_rss_mib=max(f["peak_rss_bytes"] for f in fits) / 2**20,
                           max_loss_gap=max(max(f["max_training_diff"], f["test_diff"]) for f in fits),
                           max_token_gap=max(f["max_token_diff"] for f in fits),
                           top1_changes=sum(f["top1_changes"] for f in fits),
                           wins=sum(t["runs"]["prefix"]["seconds"] < f["seconds"]
                                    for t, f in zip(trials, fits, strict=True)))
    for row in result.values():
        row["speedup"] = row["seconds"] / result["prefix"]["seconds"]
    return result


def summarize(report, *, smoke=False):
    try:
        expected = dict(PROTOCOL, steps=2 if smoke else 6)
        data = report["workloads"]
        if (any(type(report[k]) is not type(v) or report[k] != v for k, v in expected.items())
                or any(not isinstance(report[k], str) or not report[k].strip()
                       for k in ("torch", "transformers")) or data.keys() != ARMS.keys()):
            raise ValueError("inconsistent benchmark protocol")
        return {name: workload(data[name], name, expected["steps"]) for name in ARMS}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed comparison report ({exc})") from exc


def check(report, *, smoke=False):
    result = summarize(report, smoke=smoke)
    title = "GPT-2 CPU smoke test" if smoke else "GPT-2 CPU optimizer comparison"
    lines = [f"## {title}", "",
             f"Two trials of {report['steps']} updates in opposite order. Times are medians. "
             "Peak RSS is the larger process peak. Speedup divides each time by the DSC prefix time. "
             "Wins count trials where DSC prefix was faster.", "",
             "Unique batches contain distinct code fragments. Shared batches splice a common "
             "12-token start onto distinct endings for 16 input tokens in total. "
             "Prefix uses DSC direct SGD. Each `*_prefix` method gets the same DSC tree. "
             "Top-1 checks use the same 128 test targets in both trials.", "",
             "| Data | Method | Seconds | Targets/s | Encoded positions | RSS MiB | Max mean NLL gap | "
             "Max test token gap | "
             "Top-1 changes | Speedup | Wins |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, rows in result.items():
        for arm, r in rows.items():
            wins = "—" if arm == "prefix" else f'{r["wins"]}/2'
            lines.append(f'| {name} | {arm} | {r["seconds"]:.3f} | {r["tokens_per_s"]:.1f} | '
                         f'{r["encoded_positions"]} | {r["peak_rss_mib"]:.1f} | {r["max_loss_gap"]:.6g} | '
                         f'{r["max_token_gap"]:.6g} | {r["top1_changes"]}/256 | {r["speedup"]:.3f}× | {wins} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--smoke", action="store_true", help="require two updates per trial")
    args = cli.parse_args()
    try:
        print(check(json.loads(args.report.read_text(encoding="utf-8")), smoke=args.smoke))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
