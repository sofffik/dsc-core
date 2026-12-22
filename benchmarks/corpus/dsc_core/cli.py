"""Command-line tools. Responses are JSON so editors can consume them directly."""
import argparse
import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .finetune import tune_head
from .review import review
from .scoring import Scorer
from .training import METHODS, SAMPLING, train
from .weights import load_model, save_model


def summary(score):
    return dict(reused=score.reused, computed=score.computed, mean_loss=score.mean_loss,
                strategy=score.strategy)


def compare(params, before, after):
    """Give each mode the same original. Use benchmarks/edits.py for repeated timing."""
    original = Scorer(params)
    start = perf_counter()
    old = original.score(before)
    result = {"original": dict(**summary(old), seconds=perf_counter() - start)}
    for method in ("full", "prefix", "ends", "local", "auto"):
        session = copy.copy(original)
        start = perf_counter()
        scored = session.score(after, method)
        seconds = perf_counter() - start
        if method == "full":
            ref = scored
        elif not (np.array_equal(ref.predictions, scored.predictions) and
                  np.allclose(ref.losses, scored.losses, rtol=0, atol=1e-12)):
            raise ArithmeticError(f"{method} failed full-score verification")
        result[method] = dict(**summary(scored), seconds=seconds)
    return dict(**result, verified=True)


def stream(params, lines):
    """One document per process. Invalid messages leave the previous input intact."""
    session = Scorer(params)
    for line in lines:
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("expected an object")
            if msg == {"reset": True}:
                session.clear()
                yield {"reset": True}
            elif set(msg) == {"text"} and isinstance(msg["text"], str):
                yield summary(session.score(msg["text"].encode("utf-8"), "auto"))
            else:
                raise ValueError("send a text string or reset")
        except (ValueError, ArithmeticError) as exc:
            yield {"error": str(exc)}


def parser():
    p = argparse.ArgumentParser(prog="dsc-core", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="train a small example and verify a code edit")
    for action, help_text in (("train", "fit the full model from scratch"),
                              ("tune", "adapt the output layer of a frozen model"),
                              ("compare", "verify one edit against a full pass"),
                              ("review", "measure reuse between local Git commits"),
                              ("stream", "read one JSON document revision per line")):
        cmd = commands.add_parser(action, help=help_text)
        if action != "train":
            cmd.add_argument("--model", type=Path, required=True, help="trusted DSC Core .npz file")
        if action in ("train", "tune"):
            cmd.add_argument("files", type=Path, nargs="+")
            cmd.add_argument("-o", "--output", type=Path, required=True, help="new .npz checkpoint")
            cmd.add_argument("--batch-size", type=int, default=256)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--lr", type=float, default=0.01)
            cmd.add_argument("--validation", type=Path, help="separate held-out file")
        if action == "train":
            cmd.add_argument("--steps", type=int, default=200)
            cmd.add_argument("--method", choices=METHODS,
                             help="default fast for random, adaptive for aligned sampling")
            cmd.add_argument("--sampling", choices=SAMPLING, default="random")
        elif action == "tune":
            cmd.add_argument("--epochs", type=int, default=3)
            cmd.add_argument("--no-cache", action="store_true",
                             help="recompute encoder every epoch (automatic for one epoch)")
            cmd.add_argument("--max-cache-mib", type=int, default=64, help="retained features only")
        elif action == "compare":
            cmd.add_argument("before", type=Path)
            cmd.add_argument("after", type=Path)
        elif action == "review":
            cmd.add_argument("--repo", type=Path, default=Path("."))
            cmd.add_argument("--base", required=True)
            cmd.add_argument("--head", default="HEAD")
            cmd.add_argument("--max-bytes", type=int, default=1_000_000)
            cmd.add_argument("--cache-dir", type=Path, help="trusted local cache directory, off by default")
            cmd.add_argument("--max-cache-mib", type=int, default=64, help="disk budget for cached scores")
    return p


def run(args):
    if args.command == "demo":
        code = b"".join(f"def item_{i}(x):\n    return x + {i}\n\n".encode() for i in range(100))
        edited = code.replace(b"return x + 12\n", b"return x + 123\n", 1)
        yield compare(train([code], steps=24, batch_size=64), code, edited)
        return
    if args.command != "train":
        params = load_model(args.model)
    if args.command in ("train", "tune"):
        if args.output.exists():
            raise FileExistsError(f"{args.output} already exists")
        corpus = [f.read_bytes() for f in args.files]
        options = dict(batch_size=args.batch_size, seed=args.seed, lr=args.lr)
        t = perf_counter()
        if args.command == "train":
            method = args.method or ("adaptive" if args.sampling == "aligned" else "fast")
            params = train(corpus, steps=args.steps, method=method, sampling=args.sampling, **options)
        else:
            params = tune_head(params, corpus, epochs=args.epochs, cache=args.epochs > 1 and not args.no_cache,
                               max_cache_bytes=args.max_cache_mib * 1024**2, **options)
        result = dict(output=str(args.output), seconds=perf_counter() - t,
                      parameters=sum(a.size for a in params))
        if args.command == "train":
            result.update(method=method, sampling=args.sampling)
        else:
            result.update(feature_cache=args.epochs > 1 and not args.no_cache)
        if args.validation:
            check = Scorer(params).score(args.validation.read_bytes())
            if check.mean_loss is None:
                raise ValueError("validation data must contain at least 17 bytes")
            result["validation_nats_per_byte"] = check.mean_loss
        save_model(args.output, params)
        yield result
    elif args.command == "compare":
        yield compare(params, args.before.read_bytes(), args.after.read_bytes())
    elif args.command == "stream":
        yield from stream(params, sys.stdin.buffer)
    elif args.command == "review":
        yield review(args.repo, args.base, args.head, params, args.max_bytes,
                     cache_dir=args.cache_dir, max_cache_bytes=args.max_cache_mib * 1024**2)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        for obj in run(args):
            print(json.dumps(obj, allow_nan=False), flush=True)
    except (OSError, ValueError, ArithmeticError) as exc:
        p.error(str(exc))
    return 0
