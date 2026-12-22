"""Time incremental scoring on 45 adjacent revision pairs from sofffik/mlcodec.

Use a full clone containing dev history or a directory of raw snapshots.
The snapshot layout is <source path>/00.bin, 01.bin, ... newest first.
CSV goes to stdout. Progress and summary measurements go to stderr.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsc_core.model import WINDOW
from dsc_core.scoring import Scorer
from dsc_core.training import train
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text

MANIFEST = json.loads(Path(__file__).with_name("history.json").read_text(encoding="utf-8"))
METHODS = ("full", "prefix", "local")


def read_history(repo=None, snapshots=None):
    """Return verified bytes per source path, ordered from newest to oldest."""
    if (repo is None) == (snapshots is None):
        raise ValueError("provide exactly one of repo or snapshots")
    history = {}
    for path, revisions in MANIFEST["files"].items():
        versions = []
        for index, (commit, digest) in enumerate(revisions):
            if repo is None:
                data = (Path(snapshots) / path / f"{index:02d}.bin").read_bytes()
            else:
                data = subprocess.check_output(
                    ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{path}"]
                )
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"snapshot differs from {commit}:{path}")
            versions.append(data)
        history[path] = versions
    return history


def pairs(history):
    """Visit each file's edits in chronological order."""
    for path, versions in history.items():
        revisions = MANIFEST["files"][path]
        for i in reversed(range(len(versions) - 1)):
            yield path, revisions[i][0], versions[i + 1], versions[i]


def benchmark(edits, params, output):
    scorer = Scorer(params)
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["path", "revision", "targets", "correct", "sum_nll",
                     "prefix_reused", "local_reused", "old_s"] +
                    [f"{method}_{i + 1}_s" for method in METHODS for i in range(3)])
    totals = dict.fromkeys(METHODS, 0.0)
    original_time = 0.0
    wins = count = targets = correct = 0
    for count, (path, commit, old, new) in enumerate(edits, 1):
        scorer.clear()
        start = perf_counter()
        scorer.score(old, "full")
        old_s = perf_counter() - start
        original_time += old_s
        # Each shallow copy starts from exactly the same immutable model and
        # original scores. A call replaces the copy's cache only.
        if count == 1:
            for method in METHODS:
                copy.copy(scorer).score(new, method)
        times = {m: [] for m in METHODS}
        order = METHODS if count % 2 else METHODS[::-1]
        for repeat in range(3):
            results = {}
            for method in order[repeat:] + order[:repeat]:
                trial = copy.copy(scorer)
                start = perf_counter()
                results[method] = trial.score(new, method)
                times[method].append(perf_counter() - start)
            ref = results["full"]
            for method in ("prefix", "local"):
                np.testing.assert_array_equal(results[method].predictions, ref.predictions)
                np.testing.assert_allclose(results[method].losses, ref.losses,
                                           rtol=0, atol=1e-12, equal_nan=False)
        hits = int(np.sum(ref.predictions == np.frombuffer(new, np.uint8)[WINDOW:]))
        targets += len(ref.predictions)
        correct += hits
        for method in METHODS:
            totals[method] += median(times[method])
        wins += median(times["local"]) < median(times["prefix"])
        writer.writerow([path, commit, len(ref.predictions), hits, ref.losses.sum(),
                         results["prefix"].reused, results["local"].reused, old_s] +
                        [seconds for m in METHODS for seconds in times[m]])
        output.flush()
    if not targets:
        raise ValueError("no targets to score")
    print(f"Accuracy {correct}/{targets} ({correct / targets:.2%}). "
          f"Local faster than prefix on {wins}/{count} pairs.", file=sys.stderr)
    for method, seconds in totals.items():
        print(f"{method}: edits {seconds:.4f} s, including originals "
              f"{original_time + seconds:.4f} s", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path, help="full mlcodec clone containing dev history")
    source.add_argument("--snapshots", type=Path, help="raw snapshots directory")
    args = parser.parse_args()
    history = read_history(args.repo, args.snapshots)
    # Train on separate source paths. Normalise line endings across checkouts.
    corpus = [(CORPUS / "dsc_core" / name).read_text(encoding="utf-8").encode("utf-8")
              for name in ("model.py", "scoring.py", "training.py", "review.py")]
    start = perf_counter()
    params = train(corpus, steps=1200, batch_size=256, seed=42, method="baseline", sampling="random")
    print(f"Training on {sum(map(len, corpus))} bytes took {perf_counter() - start:.3f} s.",
          file=sys.stderr)
    benchmark(pairs(history), params, sys.stdout)


if __name__ == "__main__":
    main()
