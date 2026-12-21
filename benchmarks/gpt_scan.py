"""Count input rows encoded over a full epoch, without loading model weights."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch
from transformers import GPT2TokenizerFast

from edits import read_history
from gpt_data import corpus
from dsc_core.batching import encoded_rows, plan_batches
from dsc_core.gpt_checkpoint import FILES, digest
from dsc_core.tune_gpt2 import chunk_batches

BATCH_SIZE = 8
LENGTHS = (16, 64, 128, 256, 512)
SEED = 71


def shuffled(batches):
    """Shuffle rows of equal length while preserving batch shapes and tails."""
    buckets = defaultdict(list)
    for batch in batches:
        buckets[batch.shape[1]].extend(batch.tolist())
    for rows in buckets.values():
        random.Random(SEED).shuffle(rows)
    streams = {width: iter(rows) for width, rows in buckets.items()}
    for batch in batches:
        stream = streams[batch.shape[1]]
        yield torch.tensor([next(stream) for _ in batch], dtype=torch.long)


def scan_group(sequences, length, lookahead):
    batches = list(chunk_batches(sequences, BATCH_SIZE, length))
    shapes = [batch.shape for batch in batches]
    targets = sum(b * (width - 1) for b, width in shapes)
    if targets != sum(max(0, len(seq) - 1) for seq in sequences):
        raise AssertionError("incorrect number of training targets")

    def examples(data):
        # Include the final label even though it does not affect grouping.
        return Counter(tuple(row) for batch in data for row in batch.tolist())

    expected = examples(batches)

    def count(data):
        if [b.shape for b in data] != shapes or examples(data) != expected:
            raise AssertionError("batch shapes or training examples changed")
        return sum(encoded_rows(batch, "adaptive") for batch in data)

    totals = Counter(rows=sum(map(len, batches)), targets=targets)
    for key, planned, data in (("ordered", "auto", batches),
                               ("shuffled", "shuffled_auto", list(shuffled(batches)))):
        totals[key] = count(data)
        totals[planned] = count(list(plan_batches(data, batching="auto", lookahead=lookahead,
                                                  method="adaptive")))
        if totals[planned] > totals[key]:
            raise AssertionError("automatic grouping increased the encoded row count")
    return totals


def scan(groups, lookahead):
    counts = []
    for length in LENGTHS:
        totals = Counter()
        for sequences in groups:
            totals.update(scan_group(sequences, length, lookahead))
        counts.append(dict(length=length, **totals))
    return dict(groups=len(groups), files=sum(map(len, groups)), counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path)
    source.add_argument("--snapshots", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--lookahead", default=8, type=int)
    args = parser.parse_args()
    if args.lookahead < 1:
        parser.error("lookahead must be positive")
    path = args.model_dir / "tokenizer.json"
    if not path.is_file() or digest(path) != FILES["tokenizer.json"]:
        parser.error("provide the pinned GPT-2 tokenizer.json in --model-dir")
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(path))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    history = read_history(args.repo, args.snapshots)
    groups = [[encode(blob.decode("utf-8")) for blob in revisions] for revisions in history.values()]
    varied = [[encode(text) for text in corpus()["varied"]]]
    report = dict(batch_size=BATCH_SIZE, method="adaptive", lookahead=args.lookahead,
                  shuffle_seed=SEED, tokenizer_sha256=FILES["tokenizer.json"],
                  workloads=dict(history=scan(groups, args.lookahead), varied=scan(varied, args.lookahead)))
    print(json.dumps(report, separators=(",", ":")))


if __name__ == "__main__":
    main()
