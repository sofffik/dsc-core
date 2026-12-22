"""Follow 100 CPU updates from the same GPT-2 checkpoint on unique code inputs."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text

ROOT = Path(__file__).resolve().parents[1]
MODES = ("torch", "auto", "in-backward", "adamw")
VALID = "dsc_core/review.py"
TEST = "dsc_core/cli.py"
SEED = 807
LR = 5e-5


def data(folder, steps):
    from gpt2 import GPT2TokenizerFast, torch
    from gpt_data import corpus
    from gpt_target import heldout
    from dsc_core.tune_gpt2 import chunk_batches

    tokenizer = GPT2TokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, verbose=False, add_special_tokens=False)

    files = [encode(s) for s in corpus()["varied"]]
    rows = [row for b in chunk_batches(files, 8, 16) if b.shape == (8, 17) for row in b]
    pool = {tuple(row[:-1].tolist()): row for row in rows}
    sample = random.Random(SEED).sample(list(pool.values()), steps * 8)
    train = torch.stack(sample).reshape(steps, 8, 17)
    # Exclude even unaligned training windows. The second call also excludes
    # all selected validation inputs from the independent final test.
    excluded = {tuple(ids[i:i+16]) for ids in files for i in range(len(ids) - 15)}
    valid, vo = heldout(encode((CORPUS / VALID).read_text(encoding="utf-8")), excluded, rows=32)
    test, to = heldout(encode((CORPUS / TEST).read_text(encoding="utf-8")), excluded, rows=32)
    digest = hashlib.sha256()
    for tensor in (train, valid, test):
        digest.update(tensor.numpy().astype("<i8", copy=False).tobytes())
    return train, valid, test, digest.hexdigest(), dict(unique_pool=len(pool),
                                                       validation_offsets=vo, test_offsets=to)


def fit(folder, mode, steps, interval):
    import resource
    from gpt2 import load, torch, validate
    from gpt_target import mean_loss
    from dsc_core.causal import causal_loss
    from dsc_core.sgd import select_update, training_step

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    batches, valid, test, digest, metadata = data(folder, steps)
    model = load(folder, torch.device("cpu"))
    initial = mean_loss(model, valid)
    # Resolve optimizer imports outside each timer. No parameters are updated.
    torch.optim.SGD(model.parameters(), lr=LR, foreach=False)
    optimizer = "adamw" if mode == "adamw" else "sgd"
    decay = 0.01 if optimizer == "adamw" else 0.0
    losses, points = [], []
    encoded = 0
    elapsed = 0.0
    start = perf_counter()
    # Charge all arms for the same one-time copy of the file-backed weights.
    with torch.no_grad():
        for param in model.parameters():
            param.set_(param.clone())
    if mode == "torch":
        update = "standard"
        opt = torch.optim.SGD(model.parameters(), lr=LR, foreach=False)
        context = nullcontext()
    else:
        requested = "auto" if mode == "adamw" else mode
        update = select_update(model, requested, optimizer, 8, 16)["update"]
        context = training_step(model, LR, update, optimizer, decay)
    with context as step:
        for i, batch in enumerate(batches, 1):
            if mode == "torch":
                logits = model(input_ids=batch[:, :-1].contiguous(), use_cache=False).logits
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1),
                                                         batch[:, 1:].reshape(-1))
                del logits
                count = len(batch)
            else:
                loss, count = causal_loss(model, batch)
            value = loss.item()
            if not math.isfinite(value):
                raise ArithmeticError("non-finite training loss")
            losses.append(value)
            if mode == "torch":
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            else:
                step(loss)
            del loss
            encoded += count
            if i % interval == 0:
                elapsed += perf_counter() - start
                checking = perf_counter()
                score = mean_loss(model, valid)
                points.append(dict(step=i, train_s=elapsed, validation_s=perf_counter() - checking,
                                   validation_nll=score, encoded=encoded))
                print(mode, i, round(elapsed, 3), round(score, 7), file=sys.stderr, flush=True)
                start = perf_counter()

    # The test set is never consulted while choosing a checkpoint.
    results = [validate(model, b) for b in test.split(4)]
    test_loss = torch.cat([v[0] for v in results]).double().mean().item()
    top = torch.cat([v[1] for v in results]).tolist()
    run = dict(data_sha256=digest, optimizer=optimizer, update=update, weight_decay=decay,
               initial_nll=initial, training_nll=losses, points=points, test_nll=test_loss,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return dict(run=run, predictions=top, metadata=metadata)


def benchmark(folder, download, smoke):
    from gpt2 import REVISION, checkpoint, torch, transformers

    checkpoint(folder, download)
    steps, interval = (4, 2) if smoke else (100, 10)
    report = dict(revision=REVISION, trainable_parameters=124439808, device="cpu",
                  dtype="float32", steps=steps, interval=interval, batch_size=8, length=16,
                  threads=4, seed=SEED, lr=LR, private_weights=True, target_delta=0.15,
                  validation_file=VALID, test_file=TEST, torch=torch.__version__,
                  transformers=transformers.__version__, runs={})
    for mode in MODES:
        command = [sys.executable, "-I", str(Path(__file__).resolve()), "--model-dir",
                   str(folder), "--worker", mode]
        if smoke:
            command.append("--smoke")
        result = json.loads(subprocess.check_output(command, text=True))
        if mode == "torch":
            reference = result["predictions"]
            report.update(result["metadata"])
        elif any(report[k] != v for k, v in result["metadata"].items()):
            raise ValueError("dataset changed between runs")
        run = result["run"]
        run["top1_changes"] = sum(a != b for a, b in
                                  zip(reference, result["predictions"], strict=True))
        report["runs"][mode] = run
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="four steps to test the pipeline")
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux required for comparable peak RSS")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "benchmarks"))
    if args.worker:
        report = fit(args.model_dir, args.worker, 4 if args.smoke else 100,
                     2 if args.smoke else 10)
    else:
        report = benchmark(args.model_dir, args.download, args.smoke)
    print(json.dumps(report, indent=2, allow_nan=False))
