"""Compare the same model, samples, optimizer updates and held-out file in each pair."""
import argparse
import csv
import os
import sys
from time import perf_counter, process_time
from statistics import median

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from edits import read_history
from dsc_core.model import WINDOW, initialise
from dsc_core.scoring import Scorer
from dsc_core.training import _groups, batches, train


STEPS, BATCH = 120, 256
SEEDS = (41, 42, 43)


def avoided(corpus, seed, sampling):
    """Count actual rows removed by auto outside the timed run."""
    rng = np.random.default_rng(seed)
    initialise(rng)
    saved = 0
    for x, _ in batches(corpus, STEPS, BATCH, rng, sampling):
        saved += len(x) - len(_groups(x, "auto")[0])
    return saved


def pair(writer, name, seed, fit, validation, examples, removed, cache_bytes=0):
    repeats = {False: [], True: []}
    cpu = {False: [], True: []}
    models = {}
    for repeat in range(3):
        for enabled in ([True, False] if (seed + repeat) % 2 == 0 else [False, True]):
            start = perf_counter()
            t_cpu = process_time()
            models[enabled] = fit(enabled)
            cpu[enabled].append(process_time() - t_cpu)
            repeats[enabled].append(perf_counter() - start)
    elapsed = {k: median(t) for k, t in repeats.items()}
    delta = max(float(np.max(np.abs(a - b))) for a, b in zip(models[False], models[True]))
    losses = [Scorer(models[k]).score(validation, "full").mean_loss for k in (False, True)]
    if delta > 1e-8 or abs(losses[0] - losses[1]) > 1e-10:
        raise AssertionError(f"{name} seed {seed} diverged by {delta} in weights, losses {losses}")
    writer.writerow([name, seed, examples, removed, cache_bytes, elapsed[False], elapsed[True],
                     elapsed[False] / elapsed[True], *losses, delta, *repeats[False], *repeats[True], *cpu[False], *cpu[True]])
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="full mlcodec clone containing dev history")
    source.add_argument("--snapshots", help="raw snapshots directory")
    parser.add_argument("--section", choices=["training", "head", "all"], default="all")
    args = parser.parse_args()
    history = read_history(args.repo, args.snapshots)
    files = history["src_c/fdl4.c"][:4]
    validation = history["src_c/fdli.c"][0]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "seed", "targets", "encoder_rows_avoided", "cache_bytes",
                     "baseline_s", "reuse_s", "speedup", "baseline_nll", "reuse_nll", "max_param_diff"] +
                    [f"{name}_{n}_s" for name in ("baseline", "reuse", "baseline_cpu", "reuse_cpu") for n in (1, 2, 3)])
    if args.section in ("training", "all"):
        noise = [np.random.default_rng(0).bytes(sum(map(len, files)))]
        for method in ("auto", "baseline"):
            train(files, 8, BATCH, method=method, sampling="aligned")
        for name, corpus, sampling in [("revisions_random", files, "random"),
                                       ("revisions_aligned", files, "aligned"),
                                       ("random_bytes", noise, "random")]:
            for seed in SEEDS:
                def fit(enabled):
                    return train(corpus, STEPS, BATCH, seed, "auto" if enabled else "baseline",
                                 sampling=sampling)
                pair(writer, name, seed, fit, validation, STEPS * BATCH, avoided(corpus, seed, sampling))
    if args.section in ("head", "all"):
        from dsc_core.finetune import tune_head
        # Adapt from a different C source. Only the final matrix and bias change.
        base = train([history["src_c/ggufq.c"][0]], STEPS, BATCH, seed=42, method="baseline")
        corpus = files[:1]
        rows = len(corpus[0]) - WINDOW
        for cached in (False, True):
            tune_head(base, [corpus[0][:2048]], 1, BATCH, cache=cached)
        for epochs in (1, 3):
            for seed in SEEDS:
                def fit(enabled):
                    return tune_head(base, corpus, epochs, BATCH, seed, cache=enabled)
                pair(writer, f"head_{epochs}_passes", seed, fit, validation, epochs * rows,
                     (epochs - 1) * rows, rows * base[0].shape[1] * base[0].itemsize)


if __name__ == "__main__":
    main()
