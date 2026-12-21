"""Check update speed on unique inputs after warming up the same Python process."""
import argparse
import gc
import hashlib
from importlib.util import module_from_spec
import itertools
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from zipimport import zipimporter

from gpt_speed import DIGEST, DIRECT_MODES, MODES, OLD, SHA060, V060


def old_function(module, name, control="release"):
    wheel, digest = (V060, SHA060) if control == "direct" else (OLD, DIGEST)
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
        raise ValueError("unexpected reference wheel")
    importer = zipimporter(str(wheel) + "/dsc_core")
    spec = importer.find_spec(module)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return getattr(loaded, name)


def modes_for(control):
    if control == "direct":
        return DIRECT_MODES
    if control == "sparse":
        return ["torch", "fast", "sparse"]
    if control != "release":
        raise ValueError("unknown control")
    return MODES


def benchmark(folder, threads, control):
    from gpt2 import torch, load, checkpoint, GPT2TokenizerFast, transformers
    from gpt_data import corpus
    from dsc_core.batching import plan_batches
    from dsc_core.causal import causal_loss
    from dsc_core.sgd import sgd_step
    from dsc_core.tune_gpt2 import chunk_batches

    torch.set_num_threads(threads)
    checkpoint(folder, False)
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    files = [tokenizer.encode(text, verbose=False) for text in corpus()["varied"]]
    inputs = [row for b in chunk_batches(files, 8, 16) if b.shape == (8, 17) for row in b]
    unique = list({tuple(row[:-1].tolist()): row for row in inputs}.values())
    previous_loss = old_function("causal", "causal_loss", control)
    previous_plan = old_function("batching", "plan_batches", control)
    old_step = old_function("sgd", "sgd_step", control) if control == "direct" else sgd_step

    def fit(mode, batches):
        gc.collect()
        model = load(folder, torch.device("cpu"))
        if mode == "sparse":
            if model.transformer.wte.weight is not model.lm_head.weight:
                raise ValueError("expected tied GPT-2 weights")
            model.transformer.wte.sparse = True
        reference = mode in ("v050", "v060")
        plan = previous_plan if reference else plan_batches
        compute = previous_loss if reference else causal_loss
        optimizer = old_step if reference else sgd_step
        update = "in-backward" if mode in ("fast", "sparse", "v060") else "standard"
        if mode == "direct":
            update = "direct"
        values = []
        with optimizer(model, 5e-5, update) as step:
            for group in (batches[:1], batches[1:]):
                start = perf_counter()
                schedule = group if mode == "torch" else list(plan(group, batching="auto"))
                prepared = perf_counter()
                forward = backward = 0.0
                for batch in schedule:
                    t = perf_counter()
                    if mode == "torch":
                        logits = model(input_ids=batch[:, :-1].contiguous(), use_cache=False).logits
                        loss = torch.nn.functional.cross_entropy(
                            logits.flatten(0, 1), batch[:, 1:].reshape(-1))
                        del logits
                    else:
                        loss, count = compute(model, batch)
                        if count != 8:
                            raise ValueError("unexpected repeat")
                    values.append(loss.item())
                    f = perf_counter()
                    step(loss)
                    forward += f - t
                    backward += perf_counter() - f
                seconds = perf_counter() - start
        return dict(seconds=seconds, planning_s=prepared - start, forward_s=forward,
                    backward_and_update_s=backward, losses=values)

    results = []
    for i, order in enumerate(itertools.permutations(modes_for(control))):
        sample = random.Random(401 + i).sample(unique, 24)
        batches = list(torch.stack(sample).split(8))
        trial = dict(order=list(order), seed=401 + i)
        for mode in order:
            trial[mode] = fit(mode, batches)
            print(i, mode, round(trial[mode]["seconds"], 3), file=sys.stderr, flush=True)
        results.append(trial)
    return dict(control=control, threads=threads, torch=torch.__version__, transformers=transformers.__version__,
                old_wheel_sha256=SHA060 if control == "direct" else DIGEST, batch_size=8, length=16, warmup_steps=1,
                measured_steps=2, unique_pool=len(unique), trials=results)


def check(report):
    digest = SHA060 if report["control"] == "direct" else DIGEST
    candidate = "direct" if report["control"] == "direct" else "fast"
    if (type(report["threads"]) is not int or report["threads"] < 1
            or len(report["trials"]) != 6 or report["old_wheel_sha256"] != digest
            or [report[k] for k in ("batch_size", "length", "warmup_steps", "measured_steps")]
            != [8, 16, 1, 2] or report["unique_pool"] < 24):
        raise ValueError("unexpected steady-state protocol")
    modes = modes_for(report["control"])
    for index, (row, order) in enumerate(zip(report["trials"], itertools.permutations(modes), strict=True)):
        if row["order"] != list(order) or row["seed"] != 401 + index:
            raise ValueError("incorrect rotation")
        for mode in order:
            data = row[mode]
            parts = [data[k] for k in ("planning_s", "forward_s", "backward_and_update_s")]
            if (not all(math.isfinite(x) and x > 0 for x in [*parts, data["seconds"], *data["losses"]])
                    or sum(parts) > data["seconds"] + 1e-6 or len(data["losses"]) != 3
                    or max(abs(a - b) for a, b in zip(data["losses"], row["torch"]["losses"])) > 1e-4):
                raise ValueError("invalid times or mismatched updates")
    stats = {}
    for mode in modes:
        rows = [r[mode] for r in report["trials"]]
        s = {key: median(r[key] for r in rows)
             for key in ("planning_s", "forward_s", "backward_and_update_s", "seconds")}
        stats[mode] = dict(s, tokens_per_s=256 / s["seconds"])
        if mode != candidate:
            stats[mode][candidate + "_wins"] = sum(r[candidate]["seconds"] < r[mode]["seconds"]
                                            for r in report["trials"])
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--model-dir", type=Path)
    action.add_argument("--check", type=Path)
    cli.add_argument("--control", choices=("release", "sparse", "direct"), default="release")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("use a positive thread count")
    if args.check:
        print(json.dumps(check(json.loads(args.check.read_text())), indent=2))
    else:
        report = benchmark(args.model_dir, args.threads, args.control)
        check(report)
        print(json.dumps(report, indent=2, allow_nan=False))
