"""Compare direct and in-backward SGD across GPT-2 input lengths on Linux."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (32, 64, 128)
UPDATES = ("direct", "in-backward")


def fit(folder, length, update):
    import resource
    from gpt2 import GPT2TokenizerFast, load, torch
    from gpt_data import corpus
    from dsc_core.tune_gpt2 import fine_tune

    torch.set_num_threads(4)
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    files = [tokenizer.encode(s, verbose=False, add_special_tokens=False)
             for s in corpus()["varied"]]
    model = load(folder, torch.device("cpu"))
    start = perf_counter()
    with torch.no_grad():
        for p in model.parameters():
            p.set_(p.clone())
    result = fine_tune(model, files, length=length, batch_size=8, max_steps=4, update=update)
    result["train_s"] = perf_counter() - start
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result


def benchmark(folder):
    from gpt2 import REVISION, checkpoint, torch, transformers

    checkpoint(folder, False)
    report = dict(revision=REVISION, torch=torch.__version__, transformers=transformers.__version__,
                  threads=4, batch_size=8, lr=5e-5, private_weights=True, trials=[])
    for i, length in enumerate(LENGTHS):
        order = UPDATES if i % 2 == 0 else UPDATES[::-1]
        trial = dict(length=length, order=list(order))
        for update in order:
            cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--model-dir", str(folder),
                   "--worker", str(length), update]
            trial[update] = json.loads(subprocess.check_output(cmd, text=True))
            print(length, update, trial[update], file=sys.stderr, flush=True)
        report["trials"].append(trial)
    return report


def check(report):
    """Check matching exposure and mean training loss without importing PyTorch."""
    if (report["revision"] != "607a30d783dfa663caf39e06633721c8d4cfcd7e"
            or (report["threads"], report["batch_size"], report["lr"]) != (4, 8, 5e-5)
            or report["private_weights"] is not True):
        raise ValueError("unexpected GPT-2 context benchmark")
    lines = ["| Length | Update | Train s | Peak RSS MiB | Mean loss |",
             "| ---: | --- | ---: | ---: | ---: |"]
    for i, (length, trial) in enumerate(zip(LENGTHS, report["trials"], strict=True)):
        if trial["length"] != length or trial["order"] != list(UPDATES if i % 2 == 0 else UPDATES[::-1]):
            raise ValueError("invalid context length or order")
        for method in UPDATES:
            fit = trial[method]
            seconds, rss, nll = fit["train_s"], fit["peak_rss_bytes"], fit["mean_nll"]
            if (fit["optimizer"] != "sgd" or fit["weight_decay"] != 0
                    or fit["update"] != method or fit["requested_update"] != method
                    or (fit["steps"], fit["rows"], fit["encoded"], fit["targets"]) != (4, 32, 32, 32 * length)
                    or type(rss) is not int or rss <= 0
                    or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (seconds, nll))):
                raise ValueError("invalid timing, memory, exposure or loss")
            lines.append(f"| {length} | {method} | {seconds:.3f} | {rss / 2**20:.1f} | {nll:.6f} |")
        if abs(trial["direct"]["mean_nll"] - trial["in-backward"]["mean_nll"]) > 0.001:
            raise ValueError("SGD loss mismatch")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path)
    source.add_argument("--check", type=Path)
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.check:
        print(check(json.loads(args.check.read_text(encoding="utf-8"))))
        sys.exit()
    if sys.platform != "linux":
        cli.error("Linux required for comparable peak RSS")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.worker:
        report = fit(args.model_dir, int(args.worker[0]), args.worker[1])
    else:
        report = benchmark(args.model_dir)
        check(report)
    print(json.dumps(report, indent=2, allow_nan=False))
