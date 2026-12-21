"""Compare PyTorch and two consecutive DSC update implementations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "release/dsc_core-0.5.0-py3-none-any.whl"
DIGEST = "a06fac4b0f593ead1ce4f07c197174fb4a8f101d7e3aed6078616454922c057e"
MODES = ["torch", "v050", "fast"]
V060 = OLD.with_name("dsc_core-0.6.0-py3-none-any.whl")
SHA060 = "705dd79b016251ab905c8c264551217668fa39db41149829f9430471f14b963e"
DIRECT_MODES = ["torch", "v060", "direct"]
DELTA = 0.08


def prepare(options):
    """Select paired slices and exclude training input matches from validation."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from gpt2 import REVISION, checkpoint, read_history, transformers, GPT2TokenizerFast, torch
    from gpt_data import corpus
    from gpt_target import heldout
    from dsc_core.tune_gpt2 import chunk_batches
    from dsc_core.batching import plan_batches

    modes = DIRECT_MODES if options["control"] == "direct" else MODES
    folder = Path(options["model_dir"])
    checkpoint(folder, options["download"])
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    history = read_history(options["repo"], options["snapshots"])
    sources = [encode(blob.decode("utf-8")) for blob in history["src_c/fdl4.c"]]
    varied = [encode(text) for text in corpus()["varied"]]
    excluded = {tuple(ids[i:i + 16]) for ids in sources + varied for i in range(len(ids) - 16)}
    valid, offsets = heldout(encode(history["src_c/ggufq.c"][0].decode("utf-8")), excluded)
    report = dict(revision=REVISION, torch=torch.__version__, transformers=transformers.__version__,
                  validation_offsets=offsets, validation_file="src_c/ggufq.c", workloads={})
    for name, files, steps in (("varied", varied, 4), ("history", sources, 8)):
        batches = [b for b in chunk_batches(files, 8, 16) if b.shape == (8, 17)]
        rows = []
        for i in range(options["repeats"]):
            seed = 301 + i
            first = random.Random(seed).randrange(len(batches) - steps + 1)
            data = batches[first:first + steps]
            planned = list(plan_batches(data, batching="auto"))
            if sorted(torch.cat(data).tolist()) != sorted(torch.cat(planned).tolist()):
                raise ValueError("changed training examples")
            order = modes if i % 6 < 3 else modes[::-1]
            j = i % 3
            rows.append(dict(seed=seed, first=first, order=order[j:] + order[:j],
                             original=torch.stack(data).tolist(), planned=torch.stack(planned).tolist()))
        report["workloads"][name] = dict(full_batches=len(batches), steps=steps, trials=rows)
    return dict(report=report, validation=valid.tolist())


def fit(request):
    # Import one implementation per fresh process, before the benchmark helpers.
    mode = request["mode"]
    source = ROOT
    if mode in ("v050", "v060"):
        source, digest = (V060, SHA060) if mode == "v060" else (OLD, DIGEST)
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected reference wheel")
    sys.path.insert(0, str(source))
    from dsc_core.batching import plan_batches
    from dsc_core.causal import causal_loss
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from gpt2 import load, validate, sync, torch
    from torch.nn import functional as F
    from contextlib import nullcontext

    torch.set_num_threads(request["threads"])
    device = torch.device(request["device"])
    model = load(Path(request["model_dir"]), device)
    valid = torch.tensor(request["validation"])
    original, planned = map(torch.tensor, (request["original"], request["planned"]))
    # Warm up optimizer imports and read every layer before the timer.
    torch.optim.SGD(model.parameters(), lr=5e-5, foreach=False)
    initial = validate(model, valid)[0].double().mean().item()
    hooked = mode in ("fast", "v060", "direct")
    if hooked:
        from dsc_core.sgd import sgd_step
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    if request["private_weights"]:
        # Include the CLI's one-time copy in every arm, even the old wheel.
        with torch.no_grad():
            for param in model.parameters():
                param.set_(param.clone())
    if hooked:
        context = sgd_step(model, 5e-5, "direct" if mode == "direct" else "in-backward")
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=5e-5, foreach=False)
        context = nullcontext()
    encoded = 0
    checkpoints = []
    training = []
    elapsed = 0.0
    with context as step:
        t = perf_counter()
        schedule = list(planned) if mode == "torch" else list(plan_batches(original, batching="auto"))
        planning_s = perf_counter() - t
        for i, batch in enumerate(schedule, 1):
            if not hooked and request["control"] == "release":
                optimizer.zero_grad(set_to_none=True)
            if mode == "torch":
                logits = model(input_ids=batch[:, :-1].contiguous().to(device), use_cache=False).logits
                loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1).to(device))
                del logits
                encoded += len(batch)
            else:
                loss, rows = causal_loss(model, batch)
                encoded += rows
            training.append(loss.detach())
            if hooked:
                step(loss)
            else:
                loss.backward()
                optimizer.step()
                # Keep validation memory comparable when timing direct SGD.
                if request["control"] == "direct":
                    optimizer.zero_grad(set_to_none=True)
            if i % 2 == 0:
                sync(device)
                elapsed += perf_counter() - start
                check = perf_counter()
                losses, top = validate(model, valid)
                score = losses.double().mean().item()
                sync(device)
                checkpoints.append(dict(step=i, train_s=elapsed, validation_s=perf_counter() - check,
                                        validation_nll=score, encoded=encoded))
                start = perf_counter()
    if not torch.equal(torch.stack(schedule), planned):
        raise AssertionError("training order differs from the common schedule")
    if sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    else:
        rss = None
    return dict(initial_nll=initial, planning_s=planning_s, points=checkpoints,
                training_nll=torch.stack(training).cpu().tolist(), predictions=top.tolist(),
                peak_rss_bytes=rss, peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if device.type == "cuda" else None)


def worker(action, payload):
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), action],
                          input=json.dumps(payload), text=True, stdout=subprocess.PIPE,
                          check=True, env=env)
    return json.loads(proc.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshots")
    source.add_argument("--repo")
    p.add_argument("--control", choices=("release", "direct"), default="release",
                   help="direct compares torch, 0.6.0 in-backward and direct matrix updates")
    p.add_argument("--private-weights", action="store_true",
                   help="copy checkpoint weights to writable memory inside each training timer")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if min(args.threads, args.repeats) < 1 or args.repeats % 3:
        p.error("use positive threads and a positive multiple of three repeats")
    if args.control == "direct" and args.device != "cpu":
        p.error("direct uses CPU only")
    if args.private_weights and args.control != "direct":
        p.error("--private-weights requires --control direct")
    args.model_dir = str(args.model_dir.resolve())
    data = worker("prepare", vars(args))
    report = data["report"]
    report.update(device=args.device, threads=args.threads, repeats=args.repeats, batch_size=8,
                  length=16, validation_targets=256, optimizer="SGD", lr=5e-5,
                  dtype="float32", dropout=False, target_delta=DELTA, old_wheel_sha256=DIGEST)
    modes = MODES
    if args.control == "direct":
        modes = DIRECT_MODES
        report.update(control="direct", old_wheel_sha256=SHA060, private_weights=args.private_weights)
    for name, workload in report["workloads"].items():
        for trial in workload["trials"]:
            inputs = dict(original=trial.pop("original"), planned=trial.pop("planned"),
                          model_dir=args.model_dir, device=args.device, threads=args.threads,
                          validation=data["validation"], control=args.control,
                          private_weights=args.private_weights)
            predictions = {}
            for mode in trial["order"]:
                fit_data = worker("fit", dict(inputs, mode=mode))
                predictions[mode] = fit_data.pop("predictions")
                trial[mode] = fit_data
                last = fit_data["points"][-1]
                print(name, trial["seed"], mode, round(last["train_s"], 3),
                      last["encoded"], round(last["validation_nll"], 7),
                      fit_data["peak_rss_bytes"], file=sys.stderr, flush=True)
            for mode in modes[1:]:
                trial[mode]["top1_changes"] = sum(x != y for x, y in
                    zip(predictions["torch"], predictions[mode], strict=True))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] in (["prepare"], ["fit"]):
        func = prepare if sys.argv[1] == "prepare" else fit
        print(json.dumps(func(json.load(sys.stdin)), allow_nan=False))
    else:
        main()
