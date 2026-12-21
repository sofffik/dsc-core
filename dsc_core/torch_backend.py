"""Optional local Transformer and duplicate-aware training for CPU or CUDA.

Every training example is an independent 16-byte context. Positions start at
zero in each window. No attention, random masks or normalization cross examples.
"""
import argparse
import copy
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import WINDOW, _contexts, _byte_ids
from .packed import _screen, packed_batches
from .scoring import Scorer
from .training import batches


def device_for(name):
    if name not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda or auto")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch runtime")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, state, *, last_only=False, split_query=False):
        b, t, d = state.shape
        z = self.norm(state)
        if last_only and split_query:
            # Keep the original parameter and checkpoint layout. The query
            # projection now sees one token and K/V still see all tokens.
            w = self.qkv.weight
            q = F.linear(z[:, -1], w[:d]).view(b, self.heads, 1, d // self.heads)
            kv = F.linear(z, w[d:]).view(b, t, 2, self.heads, d // self.heads)
            k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        else:
            qkv = self.qkv(z).view(b, t, 3, self.heads, d // self.heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if last_only:
            # Only the last query survives the readout. Its full causal row
            # includes all keys. A 1 x t causal mask would hide keys 1..t-1.
            h = F.scaled_dot_product_attention(q[:, :, -1:, :], k, v,
                                                is_causal=False, dropout_p=0.0)
            final = state[:, -1] + self.project(h.reshape(b, d))
            return final + self.ff(final)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        state = state + self.project(h.transpose(1, 2).reshape(b, t, d))
        return state + self.ff(state)


class ByteTransformer(nn.Module):
    """Multi-head causal attention inside a fixed, independently scored window."""
    def __init__(self, width=192, heads=6, layers=3):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, heads, layers)) or width % heads:
            raise ValueError("positive dimensions required, with width divisible by heads")
        self.config = (width, heads, layers)
        self.embedding = nn.Embedding(256, width)
        self.position = nn.Parameter(torch.randn(WINDOW, width) * 0.02)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))

    def forward(self, x, *, last_only=False, split_query=False):
        if x.ndim != 2 or x.shape[1] != WINDOW:
            raise ValueError(f"expected rows of {WINDOW} byte IDs")
        states = self.embedding(x) + self.position
        if last_only:
            for i, block in enumerate(self.blocks):
                if i == len(self.blocks) - 1:
                    return self.readout(block(states, last_only=True, split_query=split_query))
                states = block(states)
        return self.readout(self.blocks(states)[:, -1])


METHODS = ("baseline", "auto", "grouped", "fast", "fast-auto", "direct", "adaptive")


@lru_cache(maxsize=1)
def cpu_fused_available():
    """Probe a separate scalar so an unsupported kernel never touches the model."""
    p = nn.Parameter(torch.ones(1, device="cpu", dtype=torch.float32))
    p.grad = torch.ones_like(p)
    try:
        torch.optim.AdamW([p], fused=True).step()
    except (RuntimeError, ValueError, TypeError):
        return False
    return True


def _packed_loss(model, x, y, inverse, *, split_query=False):
    logits = model(x, last_only=True, split_query=split_query)
    if inverse is not None:
        logits = logits.index_select(0, inverse)
    return F.cross_entropy(logits, y), len(x)


def batch_loss(model, x, y, method="auto"):
    """Return original-batch cross entropy and number of encoded rows.

    Deduplication is on the host before transfer. Expanding logits by inverse
    indices preserves the original label order and gradient multiplicities.
    """
    if type(model) is not ByteTransformer:
        raise TypeError("only the deterministic ByteTransformer is supported")
    if method not in METHODS:
        raise ValueError("unknown training method")
    x, y = _contexts(x), _byte_ids(y)
    if y.shape != (len(x),):
        raise ValueError("one target per context required")
    inverse = None
    if method == "adaptive":
        x, inverse = _screen(x)
    elif method in ("auto", "fast-auto", "grouped") and (method == "grouped" or len(x) >= 16):
        keys = x.view(np.dtype((np.void, WINDOW))).ravel()
        _, keep, idx = np.unique(keys, return_index=True, return_inverse=True)
        if method == "grouped" or len(keep) * 8 <= len(x) * 7:
            x = x[keep]
            inverse = idx.reshape(-1)
    device = model.position.device
    if method in ("fast", "fast-auto", "direct", "adaptive"):
        return _packed_loss(model, torch.tensor(x, dtype=torch.long, device=device),
                            torch.tensor(y, dtype=torch.long, device=device),
                            None if inverse is None else torch.as_tensor(inverse, dtype=torch.long, device=device),
                            split_query=method in ("direct", "adaptive"))
    logits = model(torch.tensor(x, dtype=torch.long, device=device))
    if inverse is not None:
        logits = logits.index_select(0, torch.as_tensor(inverse, dtype=torch.long, device=device))
    labels = torch.tensor(y, dtype=torch.long, device=device)
    return F.cross_entropy(logits, labels), len(x)


def fit(model, corpus, *, steps=100, batch_size=64, seed=42, method="auto",
        sampling="random", lr=0.0003):
    """Fit in place. Use fixed initial weights, seeds and sampling for comparisons.

    Fast modes pack transfers across steps but update once per minibatch.
    Fast-auto additionally shares equal inputs within each minibatch.
    Direct and adaptive also skip unused query projections. Adaptive applies
    exact duplicate grouping, with an early exit for diverse random batches.
    """
    if type(model) is not ByteTransformer:
        raise TypeError("only the deterministic ByteTransformer is supported")
    if method not in METHODS:
        raise ValueError("unknown training method")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("learning rate must be positive")
    model.train()
    device = model.position.device
    split = method in ("direct", "adaptive")
    fast = split or method in ("fast", "fast-auto")
    use_fused = fast and model.position.dtype == torch.float32 and (
        device.type == "cuda" or (split and device.type == "cpu" and cpu_fused_available()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, **({"fused": True} if use_fused else {}))
    if fast:
        iterator = packed_batches(corpus, steps, batch_size, seed, sampling, device,
                                  grouped=method in ("fast-auto", "adaptive"),
                                  screen=method == "adaptive")
    else:
        iterator = batches(corpus, steps, batch_size, np.random.default_rng(seed), sampling)
    encoded = 0
    for batch in iterator:
        opt.zero_grad(set_to_none=True)
        if fast:
            loss, count = _packed_loss(model, *batch, split_query=split)
        else:
            loss, count = batch_loss(model, *batch, method=method)
        loss.backward()
        opt.step()
        encoded += count
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss).item():
        raise ArithmeticError("non-finite training loss")
    return {"targets": steps * batch_size, "encoded": encoded, "last_batch_nll": loss.item()}


class TorchScorer(Scorer):
    """A detached snapshot. Recreate after training to use updated weights."""
    batch_size = 128

    def __init__(self, model, *, last_only=False):
        if type(model) is not ByteTransformer:
            raise TypeError("expected a ByteTransformer")
        self._last_only = last_only
        self._network = copy.deepcopy(model).eval().requires_grad_(False)
        self._previous = None

    @torch.inference_mode()
    def _predict_rows(self, tokens, rows):
        samples = tokens[rows[:, None] + np.arange(WINDOW + 1)]
        ids = torch.as_tensor(samples, device=self._network.position.device, dtype=torch.long)
        logits = self._network(ids[:, :-1], last_only=self._last_only)
        losses = F.cross_entropy(logits, ids[:, -1], reduction="none")
        values = losses.double().cpu().numpy()
        if not np.isfinite(values).all():
            raise ArithmeticError("non-finite prediction loss")
        return logits.argmax(1).byte().cpu().numpy(), values


def save_transformer(model, path):
    """Store standard float32 weights as named arrays, with no Python objects."""
    if type(model) is not ByteTransformer or any(
            v.dtype != torch.float32 for v in model.state_dict().values()):
        raise ValueError("expected a float32 ByteTransformer")
    values = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("non-finite weights")
    with open(path, "xb") as out:
        np.savez(out, architecture=np.array([1, *model.config]), **values)


def load_transformer(path, device="cpu"):
    """Load a trusted DSC Transformer checkpoint. NumPy predictor files are separate."""
    with np.load(path, allow_pickle=False) as src:
        if "architecture" not in src.files:
            raise ValueError("expected a DSC Transformer checkpoint")
        shape = src["architecture"]
        if shape.dtype.kind not in "iu" or shape.shape != (4,) or shape[0] != 1:
            raise ValueError("unsupported Transformer checkpoint")
        model = ByteTransformer(*map(int, shape[1:]))
        ref = model.state_dict()
        if sorted(src.files) != sorted([*ref, "architecture"]):
            raise ValueError("unexpected checkpoint fields")
        state = {}
        for name, target in ref.items():
            value = src[name]
            if value.dtype != np.float32 or value.shape != tuple(target.shape) or not np.isfinite(value).all():
                raise ValueError(f"invalid weights for {name}")
            state[name] = torch.from_numpy(value)
    model.load_state_dict(state)
    return model.to(device).eval()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=1)
    commands = p.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("files", nargs="+", type=Path)
    train.add_argument("--steps", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--method", choices=METHODS, default="fast-auto")
    train.add_argument("--sampling", choices=("random", "aligned"), default="random")
    train.add_argument("-o", "--output", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument("--model", type=Path, required=True)
    compare.add_argument("--fast", action="store_true", help="verify final-query scoring against the original")
    args = p.parse_args(argv)
    try:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        device = device_for(args.device)
        if args.action == "train":
            if args.output.exists():
                raise FileExistsError(args.output)
            torch.manual_seed(args.seed)
            model = ByteTransformer().to(device)
            corpus = [path.read_bytes() for path in args.files]
            start = perf_counter()
            result = fit(model, corpus, steps=args.steps, batch_size=args.batch_size,
                         seed=args.seed, method=args.method, sampling=args.sampling)
            result.update(seconds=perf_counter() - start, output=str(args.output), method=args.method)
            save_transformer(model, args.output)
        else:
            model = load_transformer(args.model, device)
            session = TorchScorer(model, last_only=args.fast)
            session.score(args.before.read_bytes())
            data = args.after.read_bytes()
            score = session.score(data, "auto")
            full = (TorchScorer(model) if args.fast else session).score(data, "full")
            diff = float(np.max(np.abs(score.losses - full.losses), initial=0))
            result = dict(reused=score.reused, computed=score.computed, max_loss_diff=diff,
                          top1_differences=int(np.count_nonzero(score.predictions != full.predictions)))
            result["verified"] = result["top1_differences"] == 0 and diff <= 1e-4
        result.update(device=str(device), parameters=sum(p.numel() for p in model.parameters()))
        print(json.dumps(result, allow_nan=False))
        return 0 if result.get("verified", True) else 1
    except (OSError, ValueError, ArithmeticError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
