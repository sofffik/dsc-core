"""Compare CPU SGD implementations with and without shared GPT-2 prefixes."""
import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("torch", "lomo", "optimi", "blocks", "direct", "prefix")
MATCHED = ("torch_prefix", "lomo_prefix", "optimi_prefix")
PREFIX = 12


def inputs(folder, workload, steps):
    from gpt_long import data

    train, valid, test, _, _ = data(folder, steps)
    test = test[:8]
    excluded = {tuple(row[:-1].tolist()) for row in test}
    if workload == "shared":
        # A controlled stress test. Keep each batch's first prefix, then
        # splice on eight distinct code suffixes including their last label.
        spare = train[:, :, PREFIX:].clone().reshape(-1, 17 - PREFIX)
        for batch in train:
            batch[:, :PREFIX] = batch[:1, :PREFIX].clone()
            seen = set()
            for row in batch:
                key = tuple(row[:-1].tolist())
                if key in seen or key in excluded:
                    for suffix in spare:
                        row[PREFIX:] = suffix
                        key = tuple(row[:-1].tolist())
                        if key not in seen and key not in excluded:
                            break
                    else:
                        raise ValueError("too few distinct training suffixes")
                seen.add(key)
    for batch in train:
        keys = {tuple(row[:-1].tolist()) for row in batch}
        if len(keys) != 8 or keys & excluded:
            raise ValueError("duplicate or held-out input in training batch")
    digest = hashlib.sha256()
    for tensor in (train, test):
        digest.update(tensor.numpy().astype("<i8", copy=False).tobytes())
    return train, valid[:4], test, digest.hexdigest()


@contextmanager
def updates(model, engine, lr):
    import optimi
    import torch
    from lomo_optim import Lomo
    from dsc_core.direct import _direct_step

    if engine == "torch":
        opt = torch.optim.SGD(model.parameters(), lr=lr, foreach=False)

        def step(loss):
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        yield step
    elif engine == "lomo":
        opt = Lomo(model, lr=lr, clip_grad_norm=None, clip_grad_value=None, weight_decay=0.)
        yield lambda loss: opt.fused_backward(loss, lr=lr)
    elif engine == "optimi":
        opt = optimi.SGD(model.parameters(), lr=lr, momentum=0., weight_decay=0.,
                         gradient_release=True, foreach=False, triton=False)
        optimi.prepare_for_gradient_release(model, opt)
        try:
            yield lambda loss: loss.backward()
        finally:
            optimi.remove_gradient_release(model)
    else:
        with _direct_step(model, lr, direct_head=engine != "blocks") as step:
            yield step


def fit(folder, workload, arm, steps):
    import resource
    # Import all contenders before the timer, including lazy SGD dependencies.
    import lomo_optim
    import optimi
    from dsc_core import direct
    from dsc_core.causal import causal_loss_stats
    from gpt2 import load, torch, validate
    from gpt_long import LR, SEED

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    train, warmup, test, digest = inputs(folder, workload, steps)
    model = load(folder, torch.device("cpu"))
    validate(model, warmup)
    torch.optim.SGD(model.parameters(), lr=LR, foreach=False)
    engine = arm.removesuffix("_prefix")
    losses = []
    encoded = 0
    start = perf_counter()
    with torch.no_grad():
        for param in model.parameters():
            param.set_(param.clone())
    with updates(model, engine, LR) as step:
        for batch in train:
            if arm in ("torch", "lomo", "optimi"):
                logits = model(input_ids=batch[:, :-1].contiguous(), use_cache=False).logits
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1),
                                                         batch[:, 1:].reshape(-1))
                del logits
                count = batch[:, :-1].numel()
            else:
                method = "prefix" if arm.endswith("prefix") else "adaptive"
                loss, _, count = causal_loss_stats(model, batch, method)
            losses.append(loss.item())
            if not math.isfinite(losses[-1]):
                raise ArithmeticError("non-finite training loss")
            step(loss)
            del loss
            encoded += count
    elapsed = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    values, top = validate(model, test)
    if not torch.isfinite(values).all():
        raise ArithmeticError("non-finite held-out loss")
    run = dict(seconds=elapsed, training_nll=losses, test_nll=values.double().mean().item(),
               peak_rss_bytes=rss, encoded_positions=encoded)
    return dict(data_sha256=digest, run=run, token_nll=values.tolist(), top=top.flatten().tolist())


def maximum_gap(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def benchmark(folder, download, smoke):
    from gpt2 import REVISION, checkpoint, torch, transformers
    from gpt_long import LR, SEED, TEST

    steps = 2 if smoke else 6
    report = dict(revision=REVISION, trainable_parameters=124439808, device="cpu",
                  dtype="float32", steps=steps, trials=2, batch_size=8, length=16,
                  shared_prefix=PREFIX, threads=4, seed=SEED, lr=LR, private_weights=True,
                  test_file=TEST, test_targets=128, torch=torch.__version__,
                  transformers=transformers.__version__, lomo_optim=version("lomo-optim"),
                  torch_optimi=version("torch-optimi"), workloads={})
    if (report["lomo_optim"], report["torch_optimi"]) != ("0.1.1", "0.3.4"):
        raise ValueError("install lomo-optim==0.1.1 and torch-optimi==0.3.4")
    checkpoint(folder, download)
    for workload, arms in (("unique", ARMS), ("shared", ARMS + MATCHED)):
        case = report["workloads"][workload] = dict(trials=[])
        for order in (arms, arms[::-1]):
            outputs = {}
            for arm in order:
                command = [sys.executable, "-I", str(Path(__file__).resolve()),
                           "--model-dir", str(folder), "--worker", arm, "--workload", workload]
                if smoke:
                    command.append("--smoke")
                out = outputs[arm] = json.loads(subprocess.check_output(command, text=True))
                if case.setdefault("data_sha256", out["data_sha256"]) != out["data_sha256"]:
                    raise ValueError("data changed between workers")
                run = out["run"]
                print(workload, arm, round(run["seconds"], 4), run["encoded_positions"],
                      round(run["test_nll"], 7), file=sys.stderr, flush=True)
            # The reference runs last on the reverse pass.
            ref = outputs["torch"]
            runs = {}
            for arm, out in outputs.items():
                run = runs[arm] = out["run"]
                run["top1_changes"] = sum(a != b for a, b in zip(out["top"], ref["top"], strict=True))
                run["max_token_diff"] = maximum_gap(out["token_nll"], ref["token_nll"])
                run["max_training_diff"] = maximum_gap(run["training_nll"], ref["run"]["training_nll"])
                run["test_diff"] = abs(run["test_nll"] - ref["run"]["test_nll"])
                if max(run["max_training_diff"], run["test_diff"]) > 1e-3:
                    raise ValueError(f"{workload} {arm} differs from PyTorch by more than 0.001 NLL")
            case["trials"].append(dict(order=order, runs=runs))
        case["median_s"] = {a: median(t["runs"][a]["seconds"] for t in case["trials"])
                            for a in arms}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="two steps instead of six")
    parser.add_argument("--worker", choices=ARMS + MATCHED, help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=("unique", "shared"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux required for comparable peak RSS")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.worker:
        report = fit(args.model_dir, args.workload, args.worker, 2 if args.smoke else 6)
    else:
        report = benchmark(args.model_dir, args.download, args.smoke)
    print(json.dumps(report, indent=2, allow_nan=False))
