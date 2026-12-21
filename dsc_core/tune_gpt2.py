"""Fine-tune a local GPT-2 checkpoint with all-token supervision and save it."""
import argparse
from itertools import islice, zip_longest
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch

from .batching import encoding_counts, plan_batches
from .causal import causal_loss_stats
from .gpt_checkpoint import checkpoint
from .sgd import resolve_weight_decay, select_update, training_step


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


def _schedule(sequences, batch_size, length, epochs, max_steps, method, batching, lookahead, limit):
    """Select the original prefix first. Never reorder across epoch boundaries."""
    positive(epochs, "epochs")
    if max_steps is not None:
        positive(max_steps, "max_steps")
    remaining = max_steps
    for _ in range(epochs):
        original = islice(chunk_batches(sequences, batch_size, length), remaining)
        for batch in plan_batches(original, batching=batching, lookahead=lookahead,
                                  method=method, limit=limit):
            yield batch
            if remaining is not None:
                remaining -= 1
                if not remaining:
                    return


def preview(sequences, *, batch_size, length, epochs=1, max_steps=None,
            method="adaptive", lookahead=8, limit=1024):
    """Compare exact encoding counts without loading weights or fitting a model."""
    sequences = list(sequences)
    steps = rows = targets = ordered = auto = 0
    ordered_positions = auto_positions = 0
    for mode in ("ordered", "auto"):
        for batch in _schedule(sequences, batch_size, length, epochs, max_steps,
                               method, mode, lookahead, limit):
            count, positions = encoding_counts(batch, method, limit)
            if mode == "ordered":
                steps += 1
                rows += len(batch)
                targets += len(batch) * (batch.size(1) - 1)
                ordered += count
                ordered_positions += positions
            else:
                auto += count
                auto_positions += positions
    # A small difference in row count need not pay for planning. This 1%
    # heuristic affects the advice only. Explicit auto always tries packing.
    extra = ordered - auto
    saved = ordered_positions - auto_positions
    recommend = 100 * saved >= ordered_positions if method == "prefix" else 100 * extra >= ordered
    counts = dict(steps=steps, rows=rows, targets=targets, ordered_encoded=ordered,
                  ordered_positions=ordered_positions, auto_positions=auto_positions,
                  extra_positions_avoided=saved, auto_encoded=auto,
                  extra_rows_avoided=extra, extra_fraction=extra / ordered,
                  suggested_batching="auto" if recommend else "ordered")
    if method == "prefix":
        # Use each method's own schedule for the comparison. This also
        # separates savings from complete duplicates and partial matches.
        reference = preview(sequences, batch_size=batch_size, length=length, epochs=epochs,
                            max_steps=max_steps, method="adaptive", lookahead=lookahead, limit=limit)
        counts.update(adaptive_ordered_positions=reference["ordered_positions"],
                      adaptive_auto_positions=reference["auto_positions"])
    return counts


def fine_tune(model, sequences, *, batch_size, length, epochs=1, lr=5e-5,
              method="adaptive", max_steps=None, batching="ordered", lookahead=8,
              update="standard", optimizer="sgd", weight_decay=None):
    """Train in place. Only automatic batching can change the order of examples."""
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if method not in ("adaptive", "baseline", "grouped", "prefix"):
        raise ValueError("unknown method")
    positive(length, "length")
    positive(batch_size, "batch_size")
    limit = getattr(getattr(model, "config", None), "n_positions", math.inf)
    if length > limit:
        raise ValueError("context exceeds the model position limit")
    sequences = list(sequences)
    decay = resolve_weight_decay(optimizer, weight_decay)
    model.eval()
    choice = select_update(model, update, optimizer, batch_size, length)
    steps = targets = rows = encoded = encoded_positions = 0
    total = 0.0
    with training_step(model, lr, choice["update"], optimizer, decay) as step:
        for tokens in _schedule(sequences, batch_size, length, epochs, max_steps,
                                method, batching, lookahead, limit):
            loss, count, positions = causal_loss_stats(model, tokens, method)
            value = loss.detach().item()
            if not math.isfinite(value):
                raise ArithmeticError("non-finite training loss")
            step(loss)
            del loss
            steps += 1
            encoded += count
            encoded_positions += positions
            rows += len(tokens)
            weight = len(tokens) * (tokens.shape[1] - 1)
            total += value * weight
            targets += weight
    return dict(choice, optimizer=optimizer, weight_decay=decay,
                steps=steps, targets=targets, rows=rows, encoded=encoded,
                encoded_positions=encoded_positions, positions_avoided=1 - encoded_positions / targets,
                mean_nll=total / targets, rows_avoided=1 - encoded / rows)


def train_files(args):
    """Preview or train on UTF-8 files. Only the optional download uses the network."""
    from transformers import GPT2TokenizerFast

    plan_only = getattr(args, "plan_only", False)
    lookahead = getattr(args, "lookahead", 8)
    batching = getattr(args, "batching", "ordered")
    update = getattr(args, "update", "standard")
    method = getattr(args, "method", "adaptive")
    optimizer = getattr(args, "optimizer", "sgd")
    decay = resolve_weight_decay(optimizer, getattr(args, "weight_decay", None))
    if optimizer == "adamw" and update not in ("standard", "auto"):
        raise ValueError("AdamW requires --update standard or --update auto")
    private_weights = getattr(args, "private_weights", False)
    if plan_only != (args.output is None):
        raise ValueError("choose either --plan-only or --output")
    if not plan_only and (args.output.exists() or args.output.is_symlink()):
        raise FileExistsError(f"choose a new output directory: {args.output}")
    if method == "prefix" and getattr(args, "device", "cpu") != "cpu":
        raise ValueError("prefix requires --device cpu")
    if update == "direct" and not plan_only and args.device != "cpu":
        raise ValueError("direct updates require --device cpu")
    if private_weights and (plan_only or args.device != "cpu"):
        raise ValueError("--private-weights requires a CPU training run")
    if not plan_only and args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    positive(args.threads, "threads")
    positive(lookahead, "lookahead")
    positive(args.batch_size, "batch_size")
    positive(args.length, "length")
    positive(args.epochs, "epochs")
    if args.max_steps is not None:
        positive(args.max_steps, "max_steps")
    # The pinned model has 1024 positions. A local checkpoint can differ.
    config = args.model_dir / "config.json"
    if plan_only or args.download:
        limit = 1024
        if not args.download and config.is_file():
            limit = json.loads(config.read_text(encoding="utf-8")).get("n_positions", limit)
            positive(limit, "n_positions")
        if args.length > limit:
            raise ValueError("context exceeds the model position limit")
    torch.set_num_threads(args.threads)
    if args.download:
        checkpoint(args.model_dir, True, tokenizer_only=plan_only)
    if not args.model_dir.is_dir():
        raise ValueError("supply a local model directory or request --download")
    tokenizer = GPT2TokenizerFast(tokenizer_file=str(args.model_dir / "tokenizer.json"))
    sequences = [tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False,
                                  verbose=False) for path in args.files]
    options = dict(batch_size=args.batch_size, length=args.length, epochs=args.epochs,
                   method=method, max_steps=args.max_steps, lookahead=lookahead)
    if plan_only:
        return dict(preview(sequences, limit=limit, **options), plan_only=True, files=len(args.files),
                    method=method, lookahead=lookahead)
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(
        str(args.model_dir.resolve()), local_files_only=True, use_safetensors=True,
        attn_implementation="sdpa").to(args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    if private_weights:
        # Only rebind storage on this freshly loaded, locally owned model.
        # parameters() yields the tied embedding and output weight once.
        with torch.no_grad():
            for param in model.parameters():
                param.set_(param.clone())
    result = fine_tune(model, sequences, lr=args.lr, batching=batching, update=update,
                       optimizer=optimizer, weight_decay=decay, **options)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    rss = None
    if sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result.update(train_s=elapsed, tokens_per_s=result["targets"] / elapsed,
                  peak_rss_bytes=rss,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                  private_weights=private_weights, method=method, device=args.device,
                  batching=batching, lookahead=lookahead,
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
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", "-o", type=Path)
    action.add_argument("--plan-only", action="store_true",
                        help="count ordered and auto inputs using the tokenizer alone")
    p.add_argument("--batching", choices=("ordered", "auto"), default="ordered",
                   help="auto can change the order of examples when it saves encodings")
    p.add_argument("--lookahead", type=int, default=8,
                   help="maximum number of adjacent equal-shape batches to plan together")
    p.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    p.add_argument("--weight-decay", type=float,
                   help="AdamW weight decay for all parameters (default 0.01). SGD uses zero")
    p.add_argument("--update", choices=("standard", "in-backward", "direct", "auto"),
                   default="standard",
                   help="auto selects a compatible update based on projected matrix storage")
    p.add_argument("--private-weights", action="store_true",
                   help="copy CPU weights once to reduce first-write overhead, using extra peak RAM")
    p.add_argument("--method", choices=("baseline", "adaptive", "grouped", "prefix"),
                   default="adaptive", help="prefix can reuse partial inputs on CPU GPT-2")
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
