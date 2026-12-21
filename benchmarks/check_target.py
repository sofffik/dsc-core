"""Recompute paired GPT-2 time-to-target results using only the standard library."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


METHODS = ["baseline", "adaptive"]
TOLERANCE = 0.001


def number(data, key, integer=False):
    value = data.get(key)
    if integer:
        if type(value) is not int or value < 1:
            raise ValueError(f"expected positive integer {key}")
    elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {key}")
    return value


def first_hit(report, run, method):
    """Validate a complete trajectory, including points after its first hit."""
    steps, gap = report["steps"], report["interval"]
    points = run["points"]
    if not isinstance(points, list) or len(points) != steps // gap:
        raise ValueError("missing or extra checkpoints")
    number(run, "initial_nll")
    number(run, "test_nll")
    hit = None
    train = elapsed = encoded = 0
    for step, point in zip(range(gap, steps + 1, gap), points):
        if number(point, "step", True) != step:
            raise ValueError("out-of-order checkpoint")
        t, e = number(point, "train_s"), number(point, "elapsed_s")
        if t <= train or e <= elapsed or e < t or e - t < elapsed - train - 1e-9:
            raise ValueError("inconsistent cumulative times")
        count = number(point, "encoded", True)
        rows = gap * report["batch_size"]
        if (not gap <= count - encoded <= rows or
                (method == "baseline" and count - encoded != rows) or
                number(point, "targets", True) != step * report["batch_size"] * report["length"]):
            raise ValueError("inconsistent row or token counts")
        train, elapsed, encoded = t, e, count
        number(point, "last_train_nll")
        if number(point, "validation_nll") <= report["target_nll"] and hit is None:
            hit = point
    if number(run, "test_step", True) != (hit["step"] if hit else steps):
        raise ValueError("test must use the first hit or the final checkpoint on a miss")
    return hit


def timing(hits, key, complete):
    ratios = [a[key] / b[key] for a, b in hits]
    return dict(baseline_s=median(a[key] for a, _ in hits) if hits else None,
                adaptive_s=median(b[key] for _, b in hits) if hits else None,
                median_paired_speedup=median(ratios) if hits else None,
                wins=sum(x > 1 for x in ratios) if hits else None,
                overall_speedup=median(ratios) if complete else None)


def summarize(report):
    """Derive all results from the raw runs. Agreement and target attainment are separate."""
    try:
        return _summarize(report)
    except (KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed trial data ({exc})") from exc


def _summarize(report):
    if (report["model"] != "openai-community/gpt2" or
            number(report, "trainable_parameters", True) != 124439808 or
            not isinstance(report["device"], str) or not report["device"].strip()):
        raise ValueError("unexpected model or device")
    for key in ("steps", "interval", "repeats", "batch_size", "length", "validation_targets", "test_targets"):
        number(report, key, True)
    if "initial_test_nll" in report:
        number(report, "initial_test_nll")
    if "lr" in report and number(report, "lr") <= 0:
        raise ValueError("expected a positive learning rate")
    for split in ("validation", "test"):
        size = report[f"{split}_targets"]
        offsets = report.get(f"{split}_offsets")
        if size % report["length"] or (offsets is not None and (
                not isinstance(offsets, list) or len(offsets) * report["length"] != size or
                any(type(i) is not int or i < 0 for i in offsets) or len(set(offsets)) != len(offsets))):
            raise ValueError(f"inconsistent {split} sample counts")
    initial, delta, target = (number(report, k) for k in ("initial_nll", "delta", "target_nll"))
    rows = report["trials"]
    if (not isinstance(rows, list) or len(rows) != report["repeats"] or
            report["steps"] % report["interval"] or report["length"] > 1024 or
            not 0 < delta <= initial or not math.isclose(initial - delta, target, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("inconsistent trial count, checkpoint schedule or target")

    counts = dict.fromkeys(METHODS, 0)
    joint, tests = [], []
    init_diff = val_diff = train_diff = 0.0
    for i, row in enumerate(rows):
        if number(row, "seed", True) != 171 + i or row["order"] != (METHODS[::-1] if i % 2 else METHODS):
            raise ValueError("unexpected seed or execution order")
        hits = [first_hit(report, row[m], m) for m in METHODS]
        for m, point in zip(METHODS, hits):
            counts[m] += point is not None
        if all(hits):
            joint.append(hits)
        a, b = (row[m] for m in METHODS)
        init_diff = max(init_diff, abs(a["initial_nll"] - b["initial_nll"]),
                        abs(a["initial_nll"] - initial), abs(b["initial_nll"] - initial))
        for x, y in zip(a["points"], b["points"]):
            val_diff = max(val_diff, abs(x["validation_nll"] - y["validation_nll"]))
            train_diff = max(train_diff, abs(x["last_train_nll"] - y["last_train_nll"]))
        if a["test_step"] == b["test_step"]:
            tests.append(abs(a["test_nll"] - b["test_nll"]))

    verified = max(init_diff, val_diff, train_diff, *tests) <= TOLERANCE
    complete = verified and len(joint) == len(rows)
    result = dict(verified=verified, pairs=len(rows), both_hit=len(joint),
                  train=timing(joint, "train_s", complete), elapsed=timing(joint, "elapsed_s", complete),
                  max_initial_diff=init_diff, max_validation_diff=val_diff, max_training_diff=train_diff,
                  max_test_diff=max(tests, default=None), test_pairs=len(tests))
    for m in METHODS:
        result[m] = dict(hits=counts[m], median_test_nll=median(r[m]["test_nll"] for r in rows),
                         median_final_validation_nll=median(r[m]["points"][-1]["validation_nll"] for r in rows))
    return result


def check(report):
    s = summarize(report)
    if json.dumps(report.get("summary"), sort_keys=True, allow_nan=False) != json.dumps(s, sort_keys=True, allow_nan=False):
        raise ValueError("stored summary differs from raw measurements")
    lines = ["## GPT-2 time to target", "",
             f'{report["device"]}, {report["steps"]} steps, checkpoint interval {report["interval"]}. '
             f'Validation target ≤ {report["target_nll"]:.6f} nats/token. '
             f'Loss agreement within {TOLERANCE} ' + ("passed." if s["verified"] else "**FAILED**."), "",
             "| Method | Hits | Median final validation NLL | Median test NLL |",
             "| --- | ---: | ---: | ---: |"]
    for m in METHODS:
        lines.append(f'| {m} | {s[m]["hits"]}/{s["pairs"]} | {s[m]["median_final_validation_nll"]:.6f} '
                     f'| {s[m]["median_test_nll"]:.6f} |')
    lines += ["", "Test loss uses the first qualifying checkpoint or the final checkpoint on a miss.",
              f'Both methods reached the target in {s["both_hit"]}/{s["pairs"]} pairs.']
    if s["both_hit"]:
        lines += ["", "Timing medians and baseline/adaptive ratios below use only pairs with two hits.", "",
                  "| Time | Baseline (s) | Adaptive (s) | Median paired ratio | Adaptive wins |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key, label in (("train", "Training"), ("elapsed", "Including validation")):
            t = s[key]
            lines.append(f'| {label} | {t["baseline_s"]:.4f} | {t["adaptive_s"]:.4f} | '
                         f'{t["median_paired_speedup"]:.3f}× | {t["wins"]}/{s["both_hit"]} |')
    if s["train"]["overall_speedup"] is None:
        lines += ["", "Overall speedup unavailable. It requires every run to reach the target and pass the loss checks."]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    try:
        data = json.loads(parser.parse_args().report.read_text(encoding="utf-8"))
        print(check(data))
        if not data["summary"]["verified"]:
            parser.error("loss differences exceeded the verification tolerance")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
