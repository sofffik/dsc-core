"""DSC Light (Sofi Budman's input-Gram correction of the Adam step) on GPT-2 small, ordinary long text.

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
        if torch.is_grad_enabled() and s.j % 10 == 0:
            s.a[n] = x.detach().reshape(-1, x.shape[-1])

    @torch.no_grad()
    def step(s):
        s.opt.step()
        j = s.j
        for n, m in s.layers.items():
            if j % 10 == 0:
                t0 = time.perf_counter()
                a = s.a.pop(n)
                S = a.T @ a / a.shape[0]
                decay = .95 ** 10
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


def run(base, mode, lr, seed, batches, val, args):
    torch.manual_seed(seed)
    model = copy.deepcopy(base).cuda().eval()
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    opt = Light(model, mode, lr, seed)
    curve, times, err = [], [], None
    try:
        for i, tokens in enumerate(batches):
            if i % args.every == 0:
                curve.append((i, G.held_out(model, val, args.batch)))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            loss, _ = G.plain_loss(model, tokens)
            loss.backward()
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
                total_s=sum(times), stat_s=stat_s,
                peak_bytes=peak, error=err)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["adamw", "light10"])
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4])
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
        base = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="sdpa")
    base.eval()
    data = G.build_data(args, tok)
    tr, va = data[args.workload]
    vr = random.Random(7)
    val = torch.tensor(G.windows(va, args.val_rows, args.length + 1, vr))
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, workload=args.workload)
    G.log(json.dumps(env))
    for si, seed in enumerate(args.seeds):
        batches = G.random_batches(tr, args.steps, args.batch, args.length, random.Random(2000 + seed))
        jobs = [(m, lr) for lr in args.lrs for m in args.modes]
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
