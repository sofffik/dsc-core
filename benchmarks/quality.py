"""Compare equally sampled NumPy runs at fixed steps and a shared validation target."""
import argparse
import csv
import os
import sys
from statistics import median
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from edits import read_history
from dsc_core import Scorer, train
from dsc_core.model import initialise
from dsc_core.training import batches, _groups, _AdaptiveGate

STEPS, SIZE, TARGET = 180, 256, 2.50
METHODS = ("baseline", "fast", "adaptive")
SEEDS = (51, 52, 53, 54, 55)


def measure(files, valid, seed, sampling, method):
    records = []
    elapsed = 0.0

    def checkpoint(step, params):
        nonlocal start, elapsed
        if step >= 100 and step % 10 == 0:
            elapsed += perf_counter() - start
            records.append((step, elapsed, [a.copy() for a in params]))
            start = perf_counter()

    start = perf_counter()
    weights = train(files, STEPS, SIZE, seed, method, sampling=sampling, on_step=checkpoint)
    # Evaluation is performed after timing the full training trajectory.
    first_step = first_time = first_loss = None
    for step, seconds, snapshot in records:
        if first_step is not None and step < STEPS:
            continue
        loss = Scorer(snapshot).score(valid, "full").mean_loss
        if first_step is None and loss <= TARGET:
            first_step, first_time, first_loss = step, seconds, loss
    rng = np.random.default_rng(seed)
    initialise(rng)
    gate = _AdaptiveGate()
    saved = sum(SIZE - len(_groups(x, method, gate)[0])
                for x, _ in batches(files, STEPS, SIZE, rng, sampling))
    return weights, dict(sampler=sampling, seed=seed, method=method, steps=STEPS,
                         skipped_rows=saved, seconds=elapsed, final_nll=loss,
                         threshold=TARGET, hit_step=first_step, hit_s=first_time,
                         hit_nll=first_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo")
    source.add_argument("--snapshots")
    args = parser.parse_args()
    data = read_history(args.repo, args.snapshots)
    files = data["src_c/fdl4.c"][:4]
    valid = data["src_c/fdli.c"][0]
    for m in METHODS:
        train(files, 6, SIZE, method=m, sampling="aligned")
    writer = None
    for sampling in ("random", "aligned"):
        results = []
        for i, seed in enumerate(SEEDS):
            order = METHODS[i % 3:] + METHODS[:i % 3]
            runs = {m: measure(files, valid, seed, sampling, m) for m in order}
            ref, control = runs["baseline"]
            for method in METHODS:
                params, row = runs[method]
                diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, params))
                row["max_param_diff"] = diff
                row["loss_diff"] = abs(row["final_nll"] - control["final_nll"])
                if row["loss_diff"] > 1e-9 or diff > 1e-7 or row["hit_step"] != control["hit_step"]:
                    raise AssertionError(f"results diverged for {sampling}, {seed}, {method}")
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                results.append(row)
            sys.stdout.flush()
        for method in METHODS:
            rows = [r for r in results if r["method"] == method]
            hits = [r["hit_s"] for r in rows if r["hit_s"] is not None]
            print(sampling, method, "fixed", median(r["seconds"] for r in rows),
                  "hits", len(hits), "time to target", median(hits) if hits else None,
                  "max diff", max(r["loss_diff"] for r in rows), file=sys.stderr)


if __name__ == "__main__":
    main()
