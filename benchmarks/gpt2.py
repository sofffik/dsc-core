"""Paired full-parameter updates of the pretrained GPT-2 small language model."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import tempfile
from time import perf_counter
from urllib.request import urlopen

import torch
from torch.nn import functional as F
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from edits import ROOT, read_history
from gpt_data import corpus, token_batches
from dsc_core.causal import causal_loss

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
FILES = {
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}
TOLERANCE = 1e-3


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint(folder, download):
    """Check the three pinned assets. Never execute model repository code."""
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = folder / name
        if not path.exists() and download:
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with tempfile.TemporaryDirectory(dir=folder) as td:
                tmp = Path(td) / name
                with urlopen(url, timeout=120) as response, tmp.open("xb") as dst:
                    shutil.copyfileobj(response, dst, length=1024 * 1024)
                if digest(tmp) != expected:
                    raise ValueError(f"download hash mismatch for {name}")
                tmp.rename(path)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"missing or incorrect {name} in model directory")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load(folder, device):
    model = GPT2LMHeadModel.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
    ).to(device).eval()
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != 124439808:
        raise ValueError("expected all 124,439,808 GPT-2 parameters to be trainable")
    return model


@torch.no_grad()
def validate(model, heldout):
    x = heldout.to(next(model.parameters()).device)
    logits = model(input_ids=x[:, :-1], use_cache=False).logits
    losses = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].reshape(-1), reduction="none")
    return losses.cpu(), logits.argmax(dim=-1).cpu()


def run(args, device, data, heldout, method):
    gc.collect()
    model = load(args.model_dir, device)
    # Pre-touch weights and make sure both methods start at the same checkpoint.
    initial, _ = validate(model, heldout)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, foreach=False)
    encoded = 0
    loss_history = []
    for batch in data:
        opt.zero_grad(set_to_none=True)
        loss, count = causal_loss(model, batch, method)
        loss.backward()
        opt.step()
        loss_history.append(loss.detach())
        encoded += count
    opt.zero_grad(set_to_none=True)
    sync(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    final, top = validate(model, heldout)
    history = torch.stack(loss_history).cpu()
    if not all(torch.isfinite(t).all() for t in (initial, final, history)):
        raise ArithmeticError("non-finite loss")
    return dict(seconds=elapsed, peak_cuda_bytes=peak, encoded=encoded,
                targets=sum(b.size(0) * (b.size(1) - 1) for b in data),
                training_nll=history.tolist(), initial_nll=initial.double().mean().item(),
                validation_nll=final.double().mean().item()), final, top


def paired(args, device, data, heldout, seed):
    methods = ["baseline", "adaptive"]
    if (seed - 71) % 2:
        methods.reverse()
    expected = 0
    for batch in data:
        n = len(set(map(tuple, batch[:, :-1].tolist())))
        expected += n if 8 * n <= 7 * len(batch) else len(batch)
    row = dict(seed=seed, order=methods)
    outputs = {}
    for method in methods:
        row[method], losses, top = run(args, device, data, heldout, method)
        outputs[method] = losses, top
    a, b = row["baseline"], row["adaptive"]
    if (a["targets"] != b["targets"] or a["targets"] != args.steps * args.batch_size * args.length
            or a["encoded"] != args.steps * args.batch_size or b["encoded"] != expected):
        raise AssertionError("inconsistent row or target count")
    (left, top_a), (right, top_b) = outputs["baseline"], outputs["adaptive"]
    row["max_training_diff"] = max(abs(x - y) for x, y in zip(a["training_nll"], b["training_nll"]))
    row["validation_diff"] = abs(a["validation_nll"] - b["validation_nll"])
    row["max_token_diff"] = (left - right).abs().max().item()
    row["top1_differences"] = int((top_a != top_b).sum())
    row["verified"] = max(row["validation_diff"], row["max_training_diff"],
                          abs(a["initial_nll"] - b["initial_nll"])) <= TOLERANCE
    return row


def summarize(rows):
    ratios = [r["baseline"]["seconds"] / r["adaptive"]["seconds"] for r in rows]
    return dict(baseline_s=median(r["baseline"]["seconds"] for r in rows),
                adaptive_s=median(r["adaptive"]["seconds"] for r in rows),
                median_paired_speedup=median(ratios), wins=sum(x > 1 for x in ratios),
                pairs=len(rows), rows_avoided=1 - sum(r["adaptive"]["encoded"] for r in rows)
                / sum(r["baseline"]["encoded"] for r in rows),
                max_validation_diff=max(r["validation_diff"] for r in rows),
                max_training_diff=max(r["max_training_diff"] for r in rows),
                max_token_diff=max(r["max_token_diff"] for r in rows),
                top1_differences=sum(r["top1_differences"] for r in rows),
                verified=all(r["verified"] for r in rows))


def benchmark(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    checkpoint(args.model_dir, args.download)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(args.model_dir / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    inputs = corpus()
    valid_text = (ROOT / "dsc_core/weights.py").read_text(encoding="utf-8")
    validation = "dsc_core/weights.py"
    if args.snapshots or args.repo:
        history = read_history(args.repo, args.snapshots)
        inputs["history"] = [x.decode("utf-8", "replace") for x in history["src_c/fdl4.c"][:4]]
        valid_text = history["src_c/fdli.c"][0].decode("utf-8", "replace")
        validation = "src_c/fdli.c"
    width = args.length + 1
    valid = torch.tensor(encode(valid_text)[:4 * width], dtype=torch.long).reshape(-1, width)
    report = dict(model=MODEL, revision=REVISION, hashes=FILES, trainable_parameters=124439808,
                  torch=torch.__version__, transformers=transformers.__version__,
                  device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  optimizer="SGD", lr=args.lr, dropout=False, dtype="float32", threads=args.threads,
                  steps=args.steps, repeats=args.repeats, batch_size=args.batch_size, length=args.length,
                  validation=validation, validation_targets=valid.size(0) * args.length,
                  tolerance=TOLERANCE, workloads={})
    for name, texts in inputs.items():
        sampling = "varied" if name == "varied" else "revisions"
        def batches(seed, steps):
            return [torch.from_numpy(x) for x in token_batches(
                texts, encode, sampling, batch_size=args.batch_size, length=args.length,
                steps=steps, seed=seed)]
        if name == "varied":
            warm = batches(100, 1)
            for method in ("baseline", "adaptive"):
                run(args, device, warm, valid, method)
        rows = []
        for seed in range(71, 71 + args.repeats):
            row = paired(args, device, batches(seed, args.steps), valid, seed)
            rows.append(row)
            print(name, seed, row["verified"], row["baseline"]["seconds"],
                  row["adaptive"]["seconds"], file=sys.stderr, flush=True)
        report["workloads"][name] = dict(trials=rows, summary=summarize(rows))
    report["verified"] = all(w["summary"]["verified"] for w in report["workloads"].values())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--download", action="store_true", help="fetch missing pinned assets from Hugging Face")
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--snapshots", type=Path)
    source.add_argument("--repo", type=Path)
    args = p.parse_args()
    if min(args.steps, args.repeats, args.batch_size, args.threads, args.length) <= 0:
        p.error("all counts must be positive")
    if args.length > 1024 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error("expected a length up to 1024 and a positive finite learning rate")
    print(json.dumps(benchmark(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
