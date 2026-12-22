"""Check one trained model against a last-byte lookup on a whole held-out file."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from edits import ROOT, WINDOW, read_history
from dsc_core.torch_backend import TorchScorer, load_transformer, device_for
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo")
    source.add_argument("--snapshots")
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load_transformer(args.model, device_for(args.device))
    counts = np.zeros((256, 256), np.int64)
    for name in ("model.py", "scoring.py", "review.py", "training.py"):
        ids = np.frombuffer((CORPUS / "dsc_core" / name).read_bytes(), np.uint8)
        np.add.at(counts, (ids[:-1], ids[1:]), 1)
    filename = "src_c/fdli.c"
    data = read_history(args.repo, args.snapshots)[filename][0]
    scored = TorchScorer(model).score(data, "full")
    ids = np.frombuffer(data, np.uint8)
    truth = ids[WINDOW:]
    prev = ids[WINDOW - 1:-1]
    # Add one to every pair count to keep all log probabilities finite.
    probabilities = (counts + 1) / (counts.sum(axis=1, keepdims=True) + 256)
    report = dict(path=filename, targets=len(truth), device=args.device,
                  transformer_accuracy=float(np.mean(scored.predictions == truth)),
                  transformer_nll=scored.mean_loss,
                  bigram_accuracy=float(np.mean(counts.argmax(1)[prev] == truth)),
                  bigram_add_one_nll=float(-np.log(probabilities[prev, truth]).mean()))
    print(json.dumps(report, indent=2, allow_nan=False))
