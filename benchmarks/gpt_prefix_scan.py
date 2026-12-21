"""Count positions saved on complete revision histories and varied Python files."""
import argparse
from collections import Counter
import json
from pathlib import Path

from edits import read_history
from gpt_scan import BATCH_SIZE, LENGTHS
from gpt_data import corpus
from transformers import GPT2TokenizerFast
from dsc_core.gpt_checkpoint import FILES, checkpoint
from dsc_core.tune_gpt2 import preview


def scan(groups):
    expected = sum(len(seq) - 1 for group in groups for seq in group)
    results = []
    for length in LENGTHS:
        result = dict(length=length, targets=expected)
        totals = Counter()
        for group in groups:
            plan = preview(group, batch_size=BATCH_SIZE, length=length, method="prefix")
            for k in ("targets", "ordered_positions", "auto_positions",
                      "adaptive_ordered_positions", "adaptive_auto_positions"):
                totals[k] += plan[k]
        if totals["targets"] != expected:
            raise ValueError("incorrect number of supervised positions")
        for method, key in (("adaptive", "adaptive_"), ("prefix", "")):
            ordered, auto = totals[key + "ordered_positions"], totals[key + "auto_positions"]
            if not 0 < auto <= ordered <= expected:
                raise ValueError("invalid position count")
            result[method] = dict(ordered=ordered, auto=auto)
        for order in ("ordered", "auto"):
            if result["prefix"][order] > result["adaptive"][order]:
                raise ValueError("prefix planning increased the number of encoded positions")
        results.append(result)
    return dict(groups=len(groups), files=sum(map(len, groups)), counts=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path)
    source.add_argument("--snapshots", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    args = parser.parse_args()
    checkpoint(args.model_dir, False, tokenizer_only=True)
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(args.model_dir / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, verbose=False, add_special_tokens=False)

    history = read_history(args.repo, args.snapshots)
    revisions = [[encode(b.decode("utf-8")) for b in rows] for rows in history.values()]
    varied = [[encode(s) for s in corpus()["varied"]]]
    report = dict(batch_size=BATCH_SIZE, lookahead=8, tokenizer_sha256=FILES["tokenizer.json"],
                  history=scan(revisions), varied=scan(varied))
    print(json.dumps(report, allow_nan=False, indent=2))
