"""Training on whole OASST1 conversation trees: one prefix tree per conversation vs its threads as separate rows.

Each root-to-leaf thread of an OASST1 conversation (English, more than one thread) is a training sample; sibling
replies make threads share their beginning. Three ways to get the same mean next-token loss of every thread:

  padded    all threads of the tree in one right-padded batch (the usual trainer)
  each      every thread alone, batch 1, losses summed (no padding, the memory floor of separate rows)
  tree      dsc_core.prefix.tree_of + dsc_core.shared_prefix.tree_loss: every shared beginning runs once

Real Qwen2.5-0.5B-Instruct, fp32, gradient checkpointing, the same chunked loss for all three; one forward and
backward per conversation (no optimizer step: the update is the same for all three). The tree loss is checked
against `padded` on every conversation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsc_core.prefix import tree_of  # noqa: E402
from dsc_core.shared_prefix import tree_loss  # noqa: E402


def chunked_ce(model, h, targets, budget=1 << 25):
    head = model.get_output_embeddings()
    rows, length = targets.shape
    chunk = max(1, budget // (head.weight.shape[0] * rows))

    def piece(hh, tt):
        return F.cross_entropy(head(hh).float().flatten(0, 1), tt.flatten(), reduction="sum")
    return sum(checkpoint(piece, h[:, s:s + chunk], targets[:, s:s + chunk], use_reentrant=False)
               for s in range(0, length, chunk))


def padded_loss(model, rows, dev):
    longest = max(map(len, rows)) - 1
    ids = torch.tensor([r[:-1] + [0] * (longest - len(r) + 1) for r in rows], device=dev)
    mask = torch.tensor([[1] * (len(r) - 1) + [0] * (longest - len(r) + 1) for r in rows], device=dev)
    targets = torch.tensor([r[1:] + [-100] * (longest - len(r) + 1) for r in rows], device=dev)
    h = model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    return chunked_ce(model, h, targets) / (targets != -100).sum(), ids.numel()


def each_loss(model, rows, dev):
    total, count = 0.0, sum(len(r) - 1 for r in rows)
    for r in rows:  # backward per thread: only one thread's activations at a time
        h = model.base_model(input_ids=torch.tensor([r[:-1]], device=dev), use_cache=False).last_hidden_state
        loss = chunked_ce(model, h, torch.tensor([r[1:]], device=dev)) / count
        loss.backward()
        total += loss.detach()
    return total, count


def tree_loss_of(model, rows, dev):
    tree = tree_of([r[:-1] for r in rows])
    longest = max(map(len, rows)) - 1
    targets = torch.tensor([r[1:] + [-100] * (longest - len(r) + 1) for r in rows])
    return tree_loss(model, tree, targets), len(tree.ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--groups", type=int, default=300, help="conversations measured (after the 3 warm-up ones)")
    p.add_argument("--cap", type=int, default=1024, help="tokens kept per thread")
    p.add_argument("--max-nodes", type=int, default=4096, help="skip conversations whose tree is larger")
    p.add_argument("--methods", nargs="+", default=["padded", "each", "tree"])
    p.add_argument("--out", required=True)
    p.add_argument("--mirror")
    p.add_argument("--data-dir", help="unused (runner compatibility)")
    a = p.parse_args()
    from prefix_scan import oasst
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"

    def log(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        for path in filter(None, [a.out, a.mirror]):
            with open(path, "a") as f:
                f.write(("R " if path == a.mirror else "") + line + "\n")
    log(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, model=a.model, cap=a.cap))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(dict(use_reentrant=False))
    model.train()  # Qwen2.5 has dropout 0: train() only switches checkpointing on
    groups, info = oasst(4 * (a.groups + 3))
    convs, skipped = [], 0
    for threads in groups:
        rows = [tok(t)["input_ids"][:a.cap] for t in threads]
        rows = [r for r in rows if len(r) >= 2]
        if len(rows) < 2:
            continue
        if len(tree_of([r[:-1] for r in rows]).ids) > a.max_nodes:
            skipped += 1
            continue
        convs.append(rows)
        if len(convs) == a.groups + 3:
            break
    log(dict(kind="data", conversations=len(convs), skipped_large=skipped, **info,
             threads=sum(map(len, convs)), tokens=sum(len(r) - 1 for c in convs for r in c)))
    fns = dict(padded=padded_loss, each=each_loss, tree=tree_loss_of)
    stats = {m: dict(time=0.0, peak=0, positions=0, oom=0) for m in a.methods}
    worst, counted = 0.0, 0
    for i, rows in enumerate(convs):
        losses, runs = {}, {}
        for m in a.methods:
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            try:
                loss, positions = fns[m](model, rows, dev)
                if m != "each":
                    loss.backward()
                torch.cuda.synchronize()
            except torch.OutOfMemoryError:
                loss = None
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                stats[m]["oom"] += 1
                continue
            runs[m] = (time.perf_counter() - t0, torch.cuda.max_memory_allocated() - base, positions)
            losses[m] = float(loss)
            del loss
        # Only conversations every method finished count, so all methods are compared on the same set.
        if i >= 3 and len(runs) == len(a.methods):  # the first 3 are warm-up
            counted += 1
            for m, (dt, peak, positions) in runs.items():
                s = stats[m]
                s["time"] += dt
                s["peak"] = max(s["peak"], peak)
                s["positions"] += positions
        if "tree" in losses and "padded" in losses:
            worst = max(worst, abs(losses["tree"] - losses["padded"]) / abs(losses["padded"]))
    model.zero_grad(set_to_none=True)
    for m, s in stats.items():
        log(dict(kind="result", method=m, conversations=counted, seconds=round(s["time"], 2),
                 peak_extra_bytes=s["peak"], positions=s["positions"], out_of_memory=s["oom"],
                 max_rel_loss_gap_tree_vs_padded=worst))
    print("ALLDONE-PART", flush=True)


if __name__ == "__main__":
    main()
