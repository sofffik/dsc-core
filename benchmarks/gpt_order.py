"""Measure the incremental effect of reordering adjacent GPT-2 minibatches."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys

import torch
import transformers
from transformers import GPT2TokenizerFast

from gpt2 import MODEL, REVISION, checkpoint, read_history, run
from gpt_data import corpus
from gpt_target import heldout
from dsc_core.batching import encoded_rows, plan_batches
from dsc_core.tune_gpt2 import chunk_batches


def compare(args, batches, test, seed, steps):
    # A contiguous slice of the actual file reader, chosen before either fit.
    start = random.Random(seed).randrange(len(batches) - steps + 1)
    data = batches[start:start + steps]
    planned = list(plan_batches(data, batching="auto", lookahead=args.lookahead))

    def examples(schedule):
        return Counter(tuple(row) for batch in schedule for row in batch.tolist())

    if examples(data) != examples(planned):
        raise AssertionError("changed training inputs or labels")
    order = ["ordered", "auto"] if seed % 2 else ["auto", "ordered"]
    trial = dict(seed=seed, first_batch=start, order=order, steps=steps)
    predictions = {}
    for mode in order:
        result, _, predictions[mode] = run(args, torch.device(args.device), data, test,
                                          "adaptive", batching=mode, lookahead=args.lookahead)
        expected = planned if mode == "auto" else data
        if (result["encoded"] != sum(encoded_rows(batch) for batch in expected)
                or result["targets"] != steps * args.batch_size * args.length):
            raise AssertionError("preview and actual training disagree")
        trial[mode] = result
        print(seed, mode, result["encoded"], round(result["seconds"], 4),
              result["validation_nll"], file=sys.stderr, flush=True)
    trial["top1_differences"] = int((predictions["ordered"] != predictions["auto"]).sum())
    return trial


def benchmark(args):
    torch.set_num_threads(1)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    checkpoint(args.model_dir, args.download)
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(args.model_dir / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    history = read_history(args.repo, args.snapshots)
    sources = [encode(v.decode("utf-8")) for v in history["src_c/fdl4.c"]]
    varied = [encode(text) for text in corpus()["varied"]]
    excluded = {tuple(ids[i:i + args.length]) for ids in sources + varied
                for i in range(len(ids) - args.length)}
    test, offsets = heldout(encode(history["src_c/ggufq.c"][0].decode("utf-8")),
                            excluded, args.length)
    report = dict(model=MODEL, revision=REVISION, trainable_parameters=124439808,
                  torch=torch.__version__, transformers=transformers.__version__,
                  device=args.device, threads=1, dtype="float32", dropout=False,
                  optimizer="SGD", lr=args.lr, method="adaptive", lookahead=args.lookahead,
                  batch_size=args.batch_size, length=args.length, repeats=args.repeats,
                  validation_file="src_c/ggufq.c", validation_offsets=offsets,
                  validation_targets=test.size(0) * args.length, workloads={})
    for name, examples, steps in (("history", sources, 8), ("varied", varied, 4)):
        # Retain complete batches only for fixed-size timed trials. The full
        # scan in gpt_scan.py includes the final partial batches as well.
        batches = [b for b in chunk_batches(examples, args.batch_size, args.length)
                   if b.shape == (args.batch_size, args.length + 1)]
        print(name, len(batches), "full batches", file=sys.stderr, flush=True)
        if name == "history":
            compare(args, batches, test, 170, 2)  # untimed warm-up pair
        trials = [compare(args, batches, test, seed, steps)
                  for seed in range(271, 271 + args.repeats)]
        report["workloads"][name] = dict(files=len(examples), full_batches=len(batches),
                                         trials=trials)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path)
    source.add_argument("--snapshots", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--lookahead", type=int, default=8)
    p.set_defaults(batch_size=8, length=16, lr=5e-5)
    args = p.parse_args()
    if min(args.repeats, args.lookahead) < 1:
        p.error("use positive repeats and lookahead")
    print(json.dumps(benchmark(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
