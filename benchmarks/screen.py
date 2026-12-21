"""Time host context grouping alone. Exclude input generation and checks."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from transformer import workload
from dsc_core.model import WINDOW
from dsc_core.packed import _compact, _screen
from dsc_core.training import batches


def manufactured(rng, size, duplicates):
    x = rng.integers(256, size=(size, WINDOW), dtype=np.uint8)
    if duplicates:
        x[-duplicates:] = x[:duplicates]
        rng.shuffle(x)
    return x


def check(x):
    rows, inverse = _compact(x)
    other, indices = _screen(x)
    np.testing.assert_array_equal(rows, other)
    if (inverse is None) != (indices is None):
        raise AssertionError("grouping decisions differ")
    if inverse is not None:
        np.testing.assert_array_equal(inverse, indices)
        np.testing.assert_array_equal(rows[inverse], x)
    else:
        np.testing.assert_array_equal(rows, x)
    return len(x) - len(np.unique(x.view(f"V{WINDOW}"))), len(x) - len(rows)


def measure(args, size, name, files=None, fraction=None):
    trials = []
    duplicates = avoided = 0
    methods = (("compact_s", _compact), ("screen_s", _screen))
    for i in range(args.repeats):
        rng = np.random.default_rng(71 + i)
        if files is None:
            data = [manufactured(rng, size, int(size * fraction)) for _ in range(args.steps)]
        else:
            data = [x for x, _ in batches(files, args.steps, size, rng, sampling=name)]
        for x in data:
            count, saved = check(x)
            if fraction is not None and count != size * fraction:
                raise AssertionError("unexpected duplicate count in manufactured data")
            duplicates += count
            avoided += saved
        order = methods if i % 2 == 0 else methods[::-1]
        trial = dict(seed=71 + i, first=order[0][0].removesuffix("_s"))
        for key, fn in order:
            start = perf_counter()
            for x in data:
                fn(x)
            trial[key] = perf_counter() - start
        trials.append(trial)
    total = args.steps * args.repeats * size
    compact, screen = (median(t[key] for t in trials) for key, _ in methods)
    return dict(workload=name, batch_size=size, requested_fraction=fraction,
                duplicate_fraction=duplicates / total, rows_avoided=avoided / total,
                compact_s=compact, screen_s=screen, ratio=compact / screen,
                wins=sum(t["screen_s"] < t["compact_s"] for t in trials),
                verified=True, trials=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--repeats", type=int, default=6)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--repo")
    source.add_argument("--snapshots")
    args = p.parse_args()
    if min(args.steps, args.repeats) < 1:
        p.error("steps and repeats must be positive")
    files = workload(args)[1] if args.repo or args.snapshots else None
    results = []
    for size in (64, 256, 1024):
        for fraction in (0, 1/16, 1/8, 1/4):
            results.append(measure(args, size, "manufactured", fraction=fraction))
        if files is not None:
            for sampling in ("random", "aligned"):
                results.append(measure(args, size, sampling, files=files))
    print(json.dumps(dict(steps=args.steps, repeats=args.repeats, numpy=np.__version__,
                          verified=True, workloads=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
