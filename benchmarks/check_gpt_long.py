"""Validate paired GPT-2 CPU trajectories and recompute time to a fixed target."""
import argparse
import json
import math
from pathlib import Path
import re


PROTOCOL = dict(revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
                trainable_parameters=124439808, device="cpu", dtype="float32",
                batch_size=8, length=16, threads=4, seed=807, lr=5e-5, private_weights=True,
                target_delta=0.15, unique_pool=841, validation_file="dsc_core/review.py",
                test_file="dsc_core/cli.py")
UPDATES = {"torch": "standard", "in-backward": "in-backward", "auto": "direct", "adamw": "standard"}
TOLERANCE = 0.001


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def protocol(report, smoke):
    expected = dict(PROTOCOL, steps=4 if smoke else 100, interval=2 if smoke else 10)
    if (any(type(report[k]) is not type(v) or report[k] != v for k, v in expected.items())
            or any(not isinstance(report[k], str) or not report[k].strip() for k in ("torch", "transformers"))
            or not isinstance(report["runs"], dict) or report["runs"].keys() != UPDATES.keys()):
        raise ValueError("inconsistent GPT-2 benchmark protocol")
    for split in ("validation", "test"):
        offsets = report[split + "_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 32
                or any(type(x) is not int or x < 0 or x % (report["length"] + 1) for x in offsets)
                or offsets != sorted(set(offsets))):
            raise ValueError(f"invalid {split} offsets")
    ref = report["runs"]["torch"]
    if (not re.fullmatch("[0-9a-f]{64}", ref["data_sha256"])
            or not number(ref["initial_nll"]) or ref["initial_nll"] < report["target_delta"]):
        raise ValueError("invalid reference data or loss")
    return ref["initial_nll"] - report["target_delta"]


def trajectory(run):
    yield from run["training_nll"]
    for point in run["points"]:
        yield point["validation_nll"]
    yield run["test_nll"]


def audit(report, mode, target):
    fit = report["runs"][mode]
    ref = report["runs"]["torch"]
    adamw = mode == "adamw"
    if (fit["data_sha256"] != ref["data_sha256"] or fit["update"] != UPDATES[mode]
            or fit["optimizer"] != ("adamw" if adamw else "sgd")
            or not number(fit["weight_decay"]) or fit["weight_decay"] != (0.01 if adamw else 0)):
        raise ValueError(f"inconsistent data, update or optimizer for {mode}")
    changes, rss = fit["top1_changes"], fit["peak_rss_bytes"]
    if (type(rss) is not int or rss <= 0 or type(changes) is not int
            or not 0 <= changes <= len(report["test_offsets"]) * report["length"]
            or (mode == "torch" and changes != 0)):
        raise ValueError(f"invalid memory or prediction count for {mode}")
    steps, interval = report["steps"], report["interval"]
    losses, points = fit["training_nll"], fit["points"]
    if (not isinstance(losses, list) or len(losses) != steps or not all(map(number, losses))
            or not isinstance(points, list) or len(points) != steps // interval
            or not number(fit["test_nll"]) or not number(fit["initial_nll"])
            or abs(fit["initial_nll"] - ref["initial_nll"]) > 1e-6):
        raise ValueError(f"missing or invalid trajectory for {mode}")

    train = checks = 0
    hit_step = target_s = None
    for step, point in zip(range(interval, steps + 1, interval), points, strict=True):
        if (type(point["step"]) is not int or point["step"] != step
                or type(point["encoded"]) is not int or point["encoded"] != step * report["batch_size"]
                or not number(point["train_s"]) or point["train_s"] <= train
                or not number(point["validation_s"]) or not point["validation_s"]
                or not number(point["validation_nll"])):
            raise ValueError(f"invalid timing, row count or validation loss at step {step} for {mode}")
        train = point["train_s"]
        checks += point["validation_s"]
        if hit_step is None and point["validation_nll"] <= target:
            hit_step, target_s = step, train + checks

    throughput = steps * report["batch_size"] * report["length"] / train
    if not math.isfinite(train + checks) or not math.isfinite(throughput):
        raise ValueError(f"invalid total timing or throughput for {mode}")
    # Compare the full SGD trajectory, including the steps after a hit.
    gap = None
    if not adamw:
        gap = max(abs(x - y) for x, y in zip(trajectory(fit), trajectory(ref), strict=True))
        if gap > TOLERANCE:
            raise ValueError(f"SGD loss differs from the PyTorch reference for {mode}")
    return dict(train_s=train, tokens_per_s=throughput,
                peak_rss_mib=rss / 2**20, hit_step=hit_step, target_s=target_s,
                validation_nll=points[-1]["validation_nll"], test_nll=fit["test_nll"],
                max_loss_gap=gap, top1_changes=changes)


def summarize(report, *, smoke=False):
    """Check a full benchmark by default. The four-step CI check is opt-in."""
    try:
        target = protocol(report, smoke)
        return dict(target_nll=target, runs={m: audit(report, m, target) for m in UPDATES})
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed GPT-2 report ({exc})") from exc


def check(report, *, smoke=False):
    summary = summarize(report, smoke=smoke)
    title = "GPT-2 smoke test" if smoke else "GPT-2 training on unique inputs"
    lines = [f"## {title}", "",
             f'{report["steps"]} CPU updates per method. Validation runs every {report["interval"]} '
             f'steps. The common target is at most {summary["target_nll"]:.6f} nats per token.', "",
             "| Run | Train s | Tokens/s | Peak RSS MiB | Hit step | Target s | Final validation NLL | "
             "Final test NLL | Max SGD loss gap | Top-1 changes |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, s in summary["runs"].items():
        target = "—" if s["target_s"] is None else f'{s["target_s"]:.3f}'
        gap = "—" if s["max_loss_gap"] is None else f'{s["max_loss_gap"]:.6g}'
        lines.append(f'| {mode} | {s["train_s"]:.3f} | {s["tokens_per_s"]:.2f} | {s["peak_rss_mib"]:.1f} '
                     f'| {s["hit_step"] or "—"} | {target} | {s["validation_nll"]:.6f} '
                     f'| {s["test_nll"]:.6f} | {gap} | {s["top1_changes"]}/512 |')
    lines += ["", "Training includes one weight copy. Time to target also includes each validation "
              "through the first measured hit. A dash in the target columns means the run missed the target.",
              "", "Test loss uses the final weights. Prediction changes count differences from PyTorch SGD "
              "on the final test. The SGD gap covers all training, validation and test losses.",
              "", "Auto selected direct SGD. AdamW uses a different optimizer and may follow a different "
              "loss trajectory. One run per method on short contexts cannot establish convergence "
              "or general speed gains."]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--smoke", action="store_true", help="require the four-step smoke protocol")
    args = cli.parse_args()
    try:
        print(check(json.loads(args.report.read_text(encoding="utf-8")), smoke=args.smoke))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
