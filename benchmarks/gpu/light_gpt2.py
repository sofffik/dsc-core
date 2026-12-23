"""DSC Light (Sofia Budman's input-Gram correction of the Adam step) on GPT-2 small, ordinary long text.

Her algorithm ("light10" in her research notes), ported to
GPT-2's Conv1D layers (weight [in, out], y = x W + b), so the map multiplies from the left:
  every projection weight W keeps its own Adam moments; d = m_hat / (sqrt(v_hat) + eps);
  C = EMA of the input Gram X^T X / n, sampled every 10 steps (decay 0.95^10);
  P = inverse(C / mean(diag C) + 0.1 I), refreshed every 10 steps;
  q = P d, grafted to |d|; 50/50 mix with d, grafted again; W <- W (1 - lr wd) - lr q.
Embedding / output weight, biases and layer norms stay with AdamW.
Modes: adamw (torch fused AdamW for everything) | light10 | rand10 (P turned by a fixed random rotation:
same eigenvalues, directions destroyed - checks that the map, not the extra machinery, helps).
fp32, eval mode (no dropout), 8 rows x 512 tokens, WikiText-103 or NumPy code.
"""
import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from transformers.pytorch_utils import Conv1D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_gpu as G  # noqa: E402

WD = 0.01


def inv(c):
    c = c / c.diag().mean().clamp_min(1e-20)
    return torch.cholesky_inverse(torch.linalg.cholesky(c + .1 * torch.eye(len(c), device=c.device, dtype=c.dtype)))


class Light:
    def __init__(s, model, mode, lr, seed):
        s.mode, s.lr, s.j = mode, lr, 0
        # "lightK": refresh the input statistics and preconditioner every K steps (her light10 is K = 10)
        s.k = int(mode[5:]) if mode.startswith("light") else 10
        s.layers = {n: m for n, m in model.named_modules() if isinstance(m, Conv1D)} if mode != "adamw" else {}
        own = {id(m.weight) for m in s.layers.values()}
        s.opt = torch.optim.AdamW([p for p in model.parameters() if id(p) not in own], lr=lr,
                                  weight_decay=WD, fused=True)
        s.st = {n: [torch.zeros_like(m.weight), torch.zeros_like(m.weight)] for n, m in s.layers.items()}
        s.a, s.C, s.P = {}, {}, {}
        s.stat_s = 0.0
        for n, m in s.layers.items():
            m.register_forward_hook(lambda mod, inp, out, n=n: s._grab(n, inp[0]))
        gen = torch.Generator().manual_seed(7000 + seed)
        s.Q = {n: torch.linalg.qr(torch.randn(m.weight.shape[0], m.weight.shape[0], generator=gen))[0]
               .to(m.weight.device) for n, m in s.layers.items()} if mode == "rand10" else {}

    def _grab(s, n, x):
        if torch.is_grad_enabled() and s.j % s.k == 0:
            # Reduce to the d x d input Gram at once: holding the inputs of every layer until the optimizer step
            # cost ~1 GB of peak memory on GPT-2 small at 8 x 512 tokens.
            t0 = time.perf_counter()
            a = x.detach().reshape(-1, x.shape[-1])
            s.a[n] = a.T @ a / a.shape[0]
            s.stat_s += time.perf_counter() - t0

    @torch.no_grad()
    def step(s):
        s.opt.step()
        j = s.j
        for n, m in s.layers.items():
            if j % s.k == 0:
                t0 = time.perf_counter()
                S = s.a.pop(n)
                decay = .95 ** s.k
                s.C[n] = decay * s.C[n] + (1 - decay) * S if n in s.C else S
                P = inv(s.C[n])
                s.P[n] = s.Q[n] @ P @ s.Q[n].T if s.Q else P
                s.stat_s += time.perf_counter() - t0
            mom, second = s.st[n]
            g = m.weight.grad
            mom.lerp_(g, .1)
            second.mul_(.999).addcmul_(g, g, value=.001)
            d = mom / (1 - .9 ** (j + 1)) / (torch.sqrt(second / (1 - .999 ** (j + 1))) + 1e-8)
            q = s.P[n] @ d
            q *= d.norm() / q.norm().clamp_min(1e-20)
            q = .5 * (d + q)
            q *= d.norm() / q.norm().clamp_min(1e-20)
            m.weight.mul_(1 - s.lr * WD).add_(q, alpha=-s.lr)
        s.j += 1

    def zero_grad(s):
        s.opt.zero_grad(set_to_none=True)
        for m in s.layers.values():
            m.weight.grad = None


def _ns(g, steps=5):
    """Muon's Newton-Schulz orthogonalisation (quintic, published coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    for _ in range(steps):
        A = x @ x.T
        x = a * x + (b * A + c * A @ A) @ x
    return x.T if tr else x


class Muon:
    """Orthogonalised Nesterov momentum (0.95) on every Conv1D projection, AdamW (rest_lr) on the rest.
    GPT-2 Conv1D stores [in, out]; the shape factor uses out/in as in the published Muon."""
    def __init__(s, model, lr, rest_lr):
        s.lr, s.j, s.stat_s = lr, 0, 0.0
        s.mats = [m.weight for m in model.modules() if isinstance(m, Conv1D)]
        own = {id(w) for w in s.mats}
        s.opt = torch.optim.AdamW([p for p in model.parameters() if id(p) not in own], lr=rest_lr,
                                  weight_decay=WD, fused=True)
        s.buf = [torch.zeros_like(w) for w in s.mats]

    @torch.no_grad()
    def step(s):
        s.opt.step()
        for w, b in zip(s.mats, s.buf):
            g = w.grad
            b.mul_(0.95).add_(g)
            u = _ns(g.add(b, alpha=0.95))
            w.mul_(1 - s.lr * WD).add_(u, alpha=-s.lr * max(1.0, w.shape[1] / w.shape[0]) ** 0.5)

    def zero_grad(s):
        s.opt.zero_grad(set_to_none=True)
        for w in s.mats:
            w.grad = None


class Soap:
    """Two-sided SOAP as published (betas 0.95/0.95, eps 1e-8, basis refresh every 10 steps by one power
    iteration + QR, first gradient only builds the bases) on every Conv1D projection; AdamW (rest_lr) on the rest.
    Same code as the SOAP reference used in Sofia Budman's optimizer tests, per matrix tables."""
    B1 = B2 = 0.95

    def __init__(s, model, lr, rest_lr, freq=10):
        s.lr, s.freq, s.k, s.started, s.stat_s = lr, freq, 0, False, 0.0
        s.mats = [m.weight for m in model.modules() if isinstance(m, Conv1D)]
        own = {id(w) for w in s.mats}
        s.opt = torch.optim.AdamW([p for p in model.parameters() if id(p) not in own], lr=rest_lr,
                                  weight_decay=WD, fused=True)
        s.m = [torch.zeros_like(w) for w in s.mats]
        s.v = [torch.zeros_like(w) for w in s.mats]
        s.F, s.Q = {}, {}

    def rot(s, i, x, back=False):
        ql, qr = s.Q[i, 0], s.Q[i, 1]
        if back:
            return ql @ x @ qr.T
        return ql.T @ x @ qr

    @torch.no_grad()
    def step(s):
        s.opt.step()
        grams = {}
        for i, w in enumerate(s.mats):
            g = w.grad
            grams[i, 0], grams[i, 1] = g @ g.T, g.T @ g
        if not s.started:
            for key, c in grams.items():
                s.F[key] = c.clone()
                s.Q[key] = torch.linalg.eigh(c.double())[1].flip(1).to(c.dtype)
            s.started = True
            return
        s.k += 1
        scale = s.lr * math.sqrt(1 - s.B2 ** s.k) / (1 - s.B1 ** s.k)
        for i, w in enumerate(s.mats):
            g = w.grad
            s.m[i].mul_(s.B1).add_(g, alpha=1 - s.B1)
            gp = s.rot(i, g)
            s.v[i].mul_(s.B2).addcmul_(gp, gp, value=1 - s.B2)
            u = s.rot(i, s.rot(i, s.m[i]) / (s.v[i].sqrt() + 1e-8), back=True)
            w.mul_(1 - s.lr * WD).add_(u, alpha=-scale)
        for key, c in grams.items():
            s.F[key].mul_(s.B2).add_(c, alpha=1 - s.B2)
        if s.k % s.freq == 0:
            t0 = time.perf_counter()
            for (i, ax), Q in list(s.Q.items()):
                F = s.F[i, ax]
                idx = ((Q.T @ F) * Q.T).sum(1).argsort(descending=True)
                s.Q[i, ax] = torch.linalg.qr(F @ Q[:, idx])[0]
                s.v[i] = s.v[i].index_select(ax, idx)
            s.stat_s += time.perf_counter() - t0

    def zero_grad(s):
        s.opt.zero_grad(set_to_none=True)
        for w in s.mats:
            w.grad = None


def make_opt(model, mode, lr, seed, rest_lr):
    if mode == "muon":
        return Muon(model, lr, rest_lr)
    if mode == "soap":
        return Soap(model, lr, rest_lr)
    return Light(model, mode, lr, seed)


def set_scale(opt, f):
    """Linear warm-up for every optimizer here: scales its own lr and its AdamW group's lr."""
    if not hasattr(opt, "_lr0"):
        opt._lr0, opt._groups = opt.lr, [(g, g["lr"]) for g in opt.opt.param_groups]
    opt.lr = opt._lr0 * f
    for g, lr in opt._groups:
        g["lr"] = lr * f


def run(base, mode, lr, seed, batches, val, args):
    torch.manual_seed(seed)
    model = copy.deepcopy(base).cuda().eval()
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    opt = make_opt(model, mode, lr, seed, args.rest_lr)
    curve, times, err = [], [], None
    try:
        for i, tokens in enumerate(batches):
            if i % args.every == 0:
                curve.append((i, G.held_out(model, val, args.batch)))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            loss, _ = G.plain_loss(model, tokens)
            loss.backward()
            if args.warmup:
                set_scale(opt, min(1.0, (i + 1) / args.warmup))
            opt.step(); opt.zero_grad()
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
            if not torch.isfinite(loss):
                err = "nonfinite"; break
        curve.append((len(batches), G.held_out(model, val, args.batch)))
    except torch.cuda.OutOfMemoryError:
        err = "OOM"
    peak = torch.cuda.max_memory_allocated()
    stat_s = opt.stat_s
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    t = sorted(times[2:]) or [None]
    return dict(kind="light", mode=mode, lr=lr, seed=seed, steps=len(batches), curve=curve,
                final=curve[-1][1] if curve else None, median_step_s=t[len(t) // 2],
                total_s=sum(times), step_s=times, stat_s=stat_s,
                peak_bytes=peak, error=err)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["adamw", "light10"])
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4])
    p.add_argument("--rest-lr", type=float, default=1e-4, help="AdamW rate for non-matrix weights (muon, soap)")
    p.add_argument("--mode-lrs", nargs="*", default=[],
                   help="per-mode rates, e.g. muon=1e-3,3e-3 soap=1e-4,3e-4 (override --lrs)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--val-rows", type=int, default=32)
    p.add_argument("--workload", choices=("text", "code"), default="text")
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--revisions", type=int, default=2)
    p.add_argument("--out", required=True)
    p.add_argument("--mirror")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--scratch", help="train from random init: LAYERSxWIDTH, e.g. 6x512 (heads = width / 64)")
    p.add_argument("--warmup", type=int, default=0, help="linear warm-up steps for every optimizer")
    args = p.parse_args()
    G.MIRROR = args.mirror
    from transformers import GPT2Config, GPT2LMHeadModel
    if args.smoke:
        tok = G.Bytes()
        cfg = GPT2Config(vocab_size=257, n_positions=512, n_embd=128, n_layer=2, n_head=4)
        cfg._attn_implementation = "sdpa"
        base = GPT2LMHeadModel(cfg)
    else:
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
        if args.scratch:
            layers, width = map(int, args.scratch.split("x"))
            cfg = GPT2Config(n_layer=layers, n_embd=width, n_head=width // 64, n_positions=1024)
            cfg._attn_implementation = "sdpa"
            torch.manual_seed(1234)  # one shared random init for every optimizer and seed
            base = GPT2LMHeadModel(cfg)
        else:
            base = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="sdpa")
    base.eval()
    data = G.build_data(args, tok)
    tr, va = data[args.workload]
    vr = random.Random(7)
    val = torch.tensor(G.windows(va, args.val_rows, args.length + 1, vr))
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, workload=args.workload,
               init=args.scratch or "gpt2", warmup=args.warmup)
    G.log(json.dumps(env))
    for si, seed in enumerate(args.seeds):
        batches = G.random_batches(tr, args.steps, args.batch, args.length, random.Random(2000 + seed))
        per = {k: [float(x) for x in v.split(",")] for k, v in (a.split("=") for a in args.mode_lrs)}
        jobs = [(m, lr) for m in args.modes for lr in per.get(m, args.lrs)]
        for mode, lr in (jobs if si % 2 == 0 else jobs[::-1]):
            r = run(base, mode, lr, seed, batches, val, args)
            r.update(env)
            with open(args.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            G.mirror_result(r)
            G.log(f"light {args.workload} {mode:8s} lr {lr:g} seed {seed} final {r['final'] and round(r['final'], 4)} "
                  f"step {r['median_step_s'] and round(r['median_step_s'], 4)} s peak {r['peak_bytes'] / 2**20:.0f} MiB "
                  f"err {r['error']}")
    G.log("DONE")


if __name__ == "__main__":
    main()
