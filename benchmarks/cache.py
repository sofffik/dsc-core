"""Time local Git reviews in separate Python processes, including startup.

By default create two commits from DSC Core sources in a temporary repository.
Pass --repo PATH --base REV --head REV for an existing local repository.
Cold and warm refer to the DSC disk cache only. OS caches are left alone.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODES = ("disabled", "cold", "warm")

# Run the same module as python -m dsc_core. Measure this interpreter only,
# excluding Git subprocesses and the parent that trained the checkpoint.
# On Linux VmHWM excludes any high-water mark inherited before exec.
CHILD = """
import runpy, sys
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text
try:
    runpy.run_module("dsc_core", run_name="__main__", alter_sys=True)
finally:
    rss = 0
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        rss = int(line.split()[1]) * 1024
        except OSError:
            pass
    elif sys.platform == "darwin":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(rss, file=sys.stderr)
"""


def fixture(repo):
    """Insert one comment into each of two files without touching a checkout."""
    repo.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_DATE="2026-01-01T00:00:00Z", GIT_COMMITTER_DATE="2026-01-01T00:00:00Z")

    def git(*args):
        subprocess.run(["git", "-C", repo, "-c", "user.name=DSC Benchmark",
                        "-c", "user.email=benchmark@example.org", *args], env=env, check=True)

    git("init", "-q", "--template=")
    for revision in ("original", "edited"):
        for name in ("training.py", "finetune.py"):
            data = (CORPUS / "dsc_core" / name).read_text(encoding="utf-8")
            if revision == "edited":
                data = data.replace("\n\n", "\n\n# Example edit.\n", 1)
            (repo / name).write_bytes(data.encode("utf-8"))
        git("add", "-A")
        git("commit", "-qm", revision)
    return repo


def run(command, cache):
    args = command + (["--cache-dir", cache] if cache is not None else [])
    start = perf_counter()
    child = subprocess.run(args, cwd=ROOT, capture_output=True)
    seconds = perf_counter() - start
    if child.returncode:
        raise RuntimeError(child.stderr.decode("utf-8", "replace"))
    report = json.loads(child.stdout)
    peak = int(child.stderr.splitlines()[-1]) or None
    storage = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) if cache else 0
    stats = dict(seconds=seconds, peak_rss_bytes=peak, cache_bytes=storage,
                 cache_hits=report["cache_hits"] if cache else 0,
                 cache_misses=report["cache_misses"] if cache else 0,
                 head_hits=sum(row.get("cache_hit") == "head" for row in report["files"]),
                 reused=report["reused"], computed=report["computed"], mean_loss=mean_loss(report))
    return report, stats


def targets(row):
    return row["computed"] + row["reused"]


def mean_loss(report):
    """Weight each file's mean by its number of predictions."""
    if not targets(report):
        return None
    return math.fsum(row["mean_loss"] * targets(row) for row in report["files"]
                     if targets(row)) / targets(report)


def equal_loss(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, abs_tol=1e-12, rel_tol=0)


def verify(reference, report):
    for key in ("base", "head", "skipped"):
        if report[key] != reference[key]:
            raise AssertionError(f"{key} changed between runs")
    for key in ("computed", "reused"):
        if sum(row[key] for row in report["files"]) != report[key]:
            raise AssertionError(f"inconsistent {key} total")
    hits = 0
    for before, after in zip(reference["files"], report["files"], strict=True):
        if any(before[k] != after[k] for k in ("path", "old_path", "status")):
            raise AssertionError("changed files differ")
        # A whole head hit skips both passes. A base hit must leave the
        # number of recomputed targets identical to the uncached review.
        hit = after.get("cache_hit")
        hits += hit is not None
        expected = 0 if hit == "head" else before["computed"]
        if hit not in (None, "head", "base") or after["computed"] != expected:
            raise AssertionError(f"unexpected work count for {before['path']}")
        if targets(before) != targets(after) or not equal_loss(before["mean_loss"], after["mean_loss"]):
            raise AssertionError(f"file score changed for {before['path']}")
    if hits != report.get("cache_hits", 0):
        raise AssertionError("inconsistent cache hit count")
    if not equal_loss(mean_loss(reference), mean_loss(report)):
        raise AssertionError("aggregate loss changed")


def benchmark(tmp, repo, base, head, repeats, prior=None):
    from dsc_core import save_model, train

    model = tmp / "model.npz"
    source = (CORPUS / "dsc_core/model.py").read_bytes()
    save_model(model, train([source], steps=50, seed=42, method="baseline"))
    command = [sys.executable, "-c", CHILD, "review", "--model", model, "--repo", repo,
               "--base", base, "--head", head]
    reference, _ = run(command, None)
    warm = tmp / "warm"
    verify(reference, run(command, warm)[0])
    modes = MODES + ("next_commit",) if prior is not None else MODES
    samples = {mode: [] for mode in modes}
    for i in range(repeats):
        shift = i % len(modes)
        with TemporaryDirectory(dir=tmp) as cold:
            caches = dict(disabled=None, cold=Path(cold), warm=warm)
            if prior is not None:
                caches["next_commit"] = tmp / f"next-{i}"
                # Prior review is outside the timer. Its head is the new base.
                previous, _ = run(command[:-4] + ["--base", prior, "--head", base], caches["next_commit"])
                if previous["head"] != reference["base"]:
                    raise AssertionError("base moved during trial")
            for mode in modes[shift:] + modes[:shift]:
                report, stats = run(command, caches[mode])
                verify(reference, report)
                samples[mode].append(stats)
    medians = {mode: median(s["seconds"] for s in rows) for mode, rows in samples.items()}
    return dict(prior=previous["base"] if prior is not None else None,
                base=reference["base"], head=reference["head"],
                files=len(reference["files"]), skipped=len(reference["skipped"]),
                targets=targets(reference), mean_loss=mean_loss(reference), verified=True,
                repeats=repeats, median_seconds=medians, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="existing local repository")
    parser.add_argument("--base", default="HEAD~1")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--prior", help="include a run primed only on prior to base")
    parser.add_argument("--repeats", type=int, default=3, help="timed calls per mode")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT))
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        repo = args.repo.resolve() if args.repo else fixture(tmp / "fixture")
        result = benchmark(tmp, repo, args.base, args.head, args.repeats, args.prior)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
