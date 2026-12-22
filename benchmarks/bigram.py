"""Check top-1 accuracy of a last-byte baseline on the edit benchmark corpus."""
import argparse
import numpy as np
from edits import ROOT, WINDOW, pairs, read_history
from pathlib import Path
CORPUS = Path(__file__).resolve().parent / "corpus"  # the 0.9.0 sources, frozen as benchmark text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo")
    source.add_argument("--snapshots")
    args = parser.parse_args()
    counts = np.zeros((256, 256), dtype=np.int64)
    for name in ("model.py", "scoring.py", "training.py", "review.py"):
        raw = (CORPUS / "dsc_core" / name).read_text(encoding="utf-8").encode("utf-8")
        x = np.frombuffer(raw, np.uint8)
        np.add.at(counts, (x[:-1], x[1:]), 1)
    predictions = counts.argmax(axis=1)
    hits = total = 0
    for _, _, _, new in pairs(read_history(args.repo, args.snapshots)):
        x = np.frombuffer(new, np.uint8)
        hits += int((predictions[x[WINDOW - 1:-1]] == x[WINDOW:]).sum())
        total += len(x) - WINDOW
    print(f"Bigram {hits}/{total} ({hits / total:.2%})")


if __name__ == "__main__":
    main()
