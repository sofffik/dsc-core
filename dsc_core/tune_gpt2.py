"""Fine-tune a local GPT-2 checkpoint with all-token supervision and save it."""
import argparse
from itertools import islice, zip_longest
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from .causal import causal_loss
from .gpt_checkpoint import checkpoint


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def chunk_batches(sequences, batch_size, length):
    """Keep every within-file target once, including partial final windows.

    Windows are visited by offset across files. The last token in one window
    becomes the first input of the next. No example needs padding.
    """
    positive(batch_size, "batch_size")
    positive(length, "length")

    def windows(seq):
        for start in range(0, len(seq) - 1, length):
            yield seq[start:start + length + 1]

    sources = [windows(seq) for seq in sequences if len(seq) >= 2]
    if not sources:
        raise ValueError("at least one file must contain two tokens")
    pending = {}
    for stripe in zip_longest(*sources):
        for row in stripe:
            if row is None:
                continue
            bucket = pending.setdefault(len(row), [])
            bucket.append(row)
            if len(bucket) == batch_size:
                yield torch.tensor(bucket, dtype=torch.long)
                bucket.clear()
    for bucket in pending.values():
        if bucket:
            yield torch.tensor(bucket, dtype=torch.long)


def fine_tune(model, sequences, *, batch_size, length, epochs=1, lr=5e-5,
              method="adaptive", max_steps=None):
    """Apply SGD in place. A short batch uses the mean over its own targets."""
    positive(epochs, "epochs")
    if max_steps is not None:
        positive(max_steps, "max_steps")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if method not in ("adaptive", "baseline", "grouped"):
        raise ValueError("unknown method")
    positive(length, "length")
    positive(batch_size, "batch_size")
    if length > getattr(getattr(model, "config", None), "n_positions", math.inf):
        raise ValueError("context exceeds the model position limit")
    sequences = list(sequences)
    model.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, foreach=False)
    steps = targets = rows = encoded = 0
    total = 0.0
    batches = (b for _ in range(epochs) for b in chunk_batches(sequences, batch_size, length))
    for tokens in islice(batches, max_steps):
        optimizer.zero_grad(set_to_none=True)
        loss, count = causal_loss(model, tokens, method)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise ArithmeticError("non-finite training loss")
        loss.backward()
        optimizer.step()
        steps += 1
        encoded += count
        rows += len(tokens)
        weight = len(tokens) * (tokens.shape[1] - 1)
        total += value * weight
        targets += weight
    optimizer.zero_grad(set_to_none=True)
    return dict(steps=steps, targets=targets, rows=rows, encoded=encoded,
                mean_nll=total / targets, rows_avoided=1 - encoded / rows)


def train_files(args):
    """Read UTF-8 locally. Only the optional pinned download uses the network."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {args.output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    positive(args.threads, "threads")
    torch.set_num_threads(args.threads)
    if args.download:
        checkpoint(args.model_dir, True)
    if not args.model_dir.is_dir():
        raise ValueError("supply a local model directory or request --download")
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(args.model_dir / "tokenizer.json"))
    sequences = [tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False,
                                  verbose=False) for path in args.files]
    model = GPT2LMHeadModel.from_pretrained(
        str(args.model_dir.resolve()), local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa").to(args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    result = fine_tune(model, sequences, batch_size=args.batch_size, length=args.length,
                       epochs=args.epochs, lr=args.lr, method=args.method, max_steps=args.max_steps)
    if args.device == "cuda":
        torch.cuda.synchronize()
    result.update(train_s=perf_counter() - start, method=args.method, device=args.device,
                  output=str(args.output), files=len(args.files))
    with torch.no_grad():
        for param in model.parameters():
            if not all(torch.isfinite(part).all().item() for part in param.reshape(-1).split(1048576)):
                raise ArithmeticError("non-finite model weights, refusing to save")
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+", help="local UTF-8 training files")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--download", action="store_true", help="fetch missing pinned GPT-2 files")
    p.add_argument("--output", "-o", type=Path, required=True)
    p.add_argument("--method", choices=("baseline", "adaptive", "grouped"), default="adaptive")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--lr", type=float, default=5e-5)
    try:
        print(json.dumps(train_files(p.parse_args(argv)), allow_nan=False))
    except (ValueError, OSError, ArithmeticError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
