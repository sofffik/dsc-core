"""Compare five scoring strategies on 45 adjacent, verified MLCodec revisions.

Write per-pair CSV to stdout and the timing summary to stderr.
"""
import argparse
import copy
import csv
import os
from statistics import median
import sys
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

if __package__:
    from .edits import ROOT, pairs, read_history
else:
    from edits import ROOT, pairs, read_history
from dsc_core.model import WINDOW
from dsc_core.scoring import Scorer
from dsc_core.training import train
from pathlib import Path
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text


METHODS = ("full", "prefix", "ends", "local", "auto")
REPEATS = 3


def measure(scorer, new, index):
    """Reuse the original cache for each trial and check every result."""
    times = {m: [] for m in METHODS}
    # Over five pairs each method occupies each position once per repeat.
    order = METHODS if (index // len(METHODS)) % 2 == 0 else METHODS[::-1]
    previous = None
    for repeat in range(-1 if index == 0 else 0, REPEATS):
        shift = (index + 2 * repeat) % len(order)
        results = {}
        for method in order[shift:] + order[:shift]:
            # A score call replaces only the copy's cache. The prior bytes,
            # predictions, losses and frozen model are shared and immutable.
            trial = copy.copy(scorer)
            start = perf_counter()
            result = trial.score(new, method)
            elapsed = perf_counter() - start
            results[method] = result
            if repeat >= 0:  # Discard the initial warm-up on the first pair.
                times[method].append(elapsed)

        ref = results["full"]
        for method in METHODS[1:]:
            result = results[method]
            np.testing.assert_array_equal(result.predictions, ref.predictions, err_msg=method)
            np.testing.assert_allclose(result.losses, ref.losses, atol=1e-12, rtol=0,
                                       equal_nan=False, err_msg=method)
        metadata = (results["auto"].strategy, [results[m].reused for m in METHODS])
        if previous is not None and metadata != previous:
            raise AssertionError(f"Strategy or reuse changed between repeats on pair {index + 1}")
        previous = metadata
    return results, times


def benchmark(edits, params, output):
    scorer = Scorer(params)
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["path", "revision", "targets", "correct", "sum_nll", "old_s", "auto_strategy"]
                    + [f"{m}_reused" for m in METHODS]
                    + [f"{m}_{i + 1}_s" for m in METHODS for i in range(REPEATS)])
    totals = dict.fromkeys(METHODS, 0.0)
    reused = dict.fromkeys(METHODS, 0)
    wins = {"ends": 0, "local": 0}
    original_time = 0.0
    targets = correct = 0
    for count, (path, commit, old, new) in enumerate(edits, 1):
        scorer.clear()
        start = perf_counter()
        scorer.score(old, "full")
        old_s = perf_counter() - start
        original_time += old_s
        results, times = measure(scorer, new, count - 1)
        ref = results["full"]
        hits = int(np.sum(ref.predictions == np.frombuffer(new, np.uint8)[WINDOW:]))
        correct += hits
        targets += len(ref.predictions)
        wall = {m: median(times[m]) for m in METHODS}
        for m in METHODS:
            totals[m] += wall[m]
            reused[m] += results[m].reused
        for m in wins:
            wins[m] += wall["auto"] < wall[m]
        writer.writerow([path, commit, len(ref.predictions), hits, ref.losses.sum(), old_s,
                         results["auto"].strategy] + [results[m].reused for m in METHODS]
                        + [t for m in METHODS for t in times[m]])
        output.flush()
    if not targets:
        raise ValueError("no targets to score")
    print(f"{count} edits, {targets} targets, {correct / targets:.2%} accuracy, "
          f"{original_time:.4f}s original passes", file=sys.stderr)
    for m in METHODS:
        print(f"{m:<8} {reused[m]:>9} reused ({reused[m] / targets:.2%}), "
              f"{totals[m]:.4f}s edits (sum of medians), "
              f"{totals[m] + original_time:.4f}s including originals", file=sys.stderr)
    for m in wins:
        print(f"Auto beat {m} on {wins[m]}/{count} edits.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="full mlcodec clone containing dev history")
    source.add_argument("--snapshots", help="raw snapshots directory")
    args = parser.parse_args()
    history = read_history(args.repo, args.snapshots)
    # Keep the training data independent of the measured scoring implementation.
    text = (CORPUS / "dsc_core" / "model.py").read_text(encoding="utf-8")
    params = train([text.encode("utf-8")], steps=200, batch_size=256, seed=42,
                   method="baseline", sampling="random")
    benchmark(pairs(history), params, sys.stdout)


if __name__ == "__main__":
    main()
