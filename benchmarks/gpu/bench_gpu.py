"""GPU comparison of DSC Core with PyTorch, LOMO and Optimi on GPT-2 small.

Two independent parts (run them as separate jobs):

  update  Same loss, different ways to apply the update. Ordinary long text and code,
          no repeated rows. fp32 unless the method name says amp.
  input   Same update (torch AdamW, fused, fp32), different ways to build the loss:
          all rows, torch.unique grouping, DSC grouped / adaptive, plain shared prefix
          through the KV cache, DSC prefix tree. Data: ordinary text, real file revisions,
          batches with ~27 % repeated rows, a shared prompt.

Every run: fresh copy of the same weights, `warm` untimed steps, `steps` timed steps
(CUDA synchronised around each step), held-out loss after training, peak CUDA memory.
Seeds change the batches; the method order is reversed on odd seeds.
Output: one JSON line per run (--out). --smoke runs a tiny random GPT-2 on local files.
"""
import argparse
import contextlib
import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # the dsc_core package of this checkout


MIRROR = None  # Colab runner log: results travel home inside it


def log(*a):
    line = " ".join(map(str, a)).replace("Traceback", "TB")
    print(line, flush=True)
    if MIRROR:
        with open(MIRROR, "a") as f:
            f.write(line + "\n")


def mirror_result(r):
    if MIRROR:
        import base64, zlib
        with open(MIRROR, "a") as f:
            f.write("R " + base64.b64encode(zlib.compress(json.dumps(r).encode())).decode() + "\n")


# --------------------------------------------------------------------------- data
class Bytes:
    """Byte tokenizer for the offline smoke test."""
    vocab_size = 257

    def encode(self, text):
        return list(text.encode("utf-8", "replace"))


def windows(seqs, n, width, rng):
    seqs = [s for s in seqs if len(s) > width]
    rows = []
    for _ in range(n):
        s = rng.choice(seqs)
        i = rng.randrange(0, len(s) - width)
        rows.append(s[i:i + width])
    return rows


def random_batches(seqs, steps, B, L, rng):
    return [torch.tensor(windows(seqs, B, L + 1, rng)) for _ in range(steps)]


def dup_batches(seqs, steps, B, L, rng, frac=0.27):
    out = []
    for _ in range(steps):
        rows = windows(seqs, B, L + 1, rng)
        for i in range(1, B):
            if rng.random() < frac:
                rows[i] = rows[rng.randrange(0, i)]
        out.append(torch.tensor(rows))
    return out


def prompt_batches(prompt, seqs, steps, B, L, P, rng):
    out = []
    for _ in range(steps):
        tails = windows(seqs, B, L + 1 - P, rng)
        out.append(torch.tensor([prompt[:P] + t for t in tails]))
    return out


def revision_batches(revs, steps, B, L, rng):
    """Package's own chunking: windows at the same offset of every revision are adjacent."""
    from dsc_core.tune_gpt2 import chunk_batches
    full = [b for b in chunk_batches(revs, B, L) if b.shape == (B, L + 1)]
    if len(full) < steps:
        raise SystemExit(f"only {len(full)} full revision batches")
    start = rng.randrange(0, len(full) - steps + 1)
    return full[start:start + steps]


def git_revisions(repo, paths, per_file):
    revs = []
    for path in paths:
        hashes = subprocess.run(["git", "-C", str(repo), "log", f"-n{per_file}", "--format=%H", "--", path],
                                capture_output=True, text=True, check=True).stdout.split()
        for h in hashes:
            r = subprocess.run(["git", "-C", str(repo), "show", f"{h}:{path}"], capture_output=True)
            if r.returncode == 0:
                revs.append(r.stdout.decode("utf-8", "replace"))
    return revs


def build_data(args, tok):
    """Return {name: (texts for training, texts for held-out)} plus revisions and the prompt."""
    root = Path(args.data_dir)
    if args.smoke:
        files = sorted((HERE.parent.parent / "dsc_core").glob("*.py"))
        texts = [f.read_text(encoding="utf-8") for f in files]
        text_tr, text_va = texts[:-4], texts[-4:]
        code_tr, code_va = text_tr, text_va
        revs = git_revisions(HERE.parent.parent, ["README.md", "dsc_core/tune_gpt2.py"], 6)
        prompt_text = (HERE.parent.parent / "docs" / "GPT2.md").read_text(encoding="utf-8")
    else:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        def lines(split):
            f = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/{split}-00000-of-0000"
                                f"{2 if split == 'train' else 1}.parquet", repo_type="dataset")
            return pd.read_parquet(f)["text"].tolist()

        def articles(split, limit):
            out, cur = [], []
            for line in lines(split):
                if line.startswith(" = ") and not line.startswith(" = = ") and cur:
                    out.append("".join(cur)); cur = []
                    if len(out) >= limit:
                        break
                cur.append(line)
            return out
        text_tr, text_va = articles("train", 3000), articles("test", 60)
        code = sorted(p for p in (root / "numpy").rglob("*.py") if p.stat().st_size > 4000)
        rng = random.Random(0); rng.shuffle(code)
        code_texts = [p.read_text(encoding="utf-8", errors="replace") for p in code]
        code_va, code_tr = code_texts[:40], code_texts[40:]
        revs = git_revisions(root / "flask", ["src/flask/app.py", "src/flask/helpers.py",
                                              "src/flask/cli.py", "src/flask/ctx.py"], args.revisions)
        prompt_text = (root / "flask" / "README.md").read_text(encoding="utf-8") + \
            (root / "flask" / "src" / "flask" / "config.py").read_text(encoding="utf-8")
    enc = lambda ts: [tok.encode(t) for t in ts]
    return dict(text=(enc(text_tr), enc(text_va)), code=(enc(code_tr), enc(code_va)),
                revs=enc(revs), prompt=tok.encode(prompt_text))


def workloads(part, data, args, seed):
    every = _workloads(part, data, args, seed)
    return {k: v for k, v in every.items() if not args.workloads or k in args.workloads}


def _workloads(part, data, args, seed):
    rng = random.Random(1000 + seed)
    n = args.warm + args.steps
    B, L = args.batch, args.length
    text_tr, text_va = data["text"]
    code_tr, code_va = data["code"]
    vr = random.Random(7)  # held-out rows do not depend on the seed
    val = lambda seqs: torch.tensor(windows(seqs, args.val_rows, L + 1, vr))
    if part == "update":
        return {"text": (random_batches(text_tr, n, B, L, rng), val(text_va)),
                "code": (random_batches(code_tr, n, B, L, rng), val(code_va))}
    P1, P2 = int(L * 0.75), int(L * 0.875)
    return {"text": (random_batches(text_tr, n, B, L, rng), val(text_va)),
            "revisions": (revision_batches(data["revs"], n, B, L, rng), val(code_va)),
            "dups27": (dup_batches(text_tr, n, B, L, rng), val(text_va)),
            f"prompt{P1}": (prompt_batches(data["prompt"], text_tr, n, B, L, P1, rng), val(text_va)),
            f"prompt{P2}": (prompt_batches(data["prompt"], text_tr, n, B, L, P2, rng), val(text_va))}


# --------------------------------------------------------------------------- losses
def plain_loss(model, tokens):
    dev = model.transformer.wte.weight.device
    x, y = tokens[:, :-1].to(dev), tokens[:, 1:].to(dev)
    logits = model(input_ids=x, use_cache=False).logits
    return F.cross_entropy(logits.flatten(0, 1).float(), y.reshape(-1)), x.numel()


def unique_loss(model, tokens):
    """Plain torch.unique grouping. Identical inputs share every target except the last one."""
    dev = model.transformer.wte.weight.device
    x, y = tokens[:, :-1].to(dev), tokens[:, 1:].to(dev)
    u, inv, cnt = torch.unique(x, dim=0, return_inverse=True, return_counts=True)
    B, L = x.shape
    if len(u) == B:
        return plain_loss(model, tokens)
    logits = model(input_ids=u, use_cache=False).logits
    ce = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), u[:, 1:].reshape(-1), reduction="none")
    s = (ce.view(len(u), L - 1).sum(1) * cnt).sum()
    s = s + F.cross_entropy(logits[inv, -1].float(), y[:, -1], reduction="sum")
    return s / (B * L), u.numel()


def _cache_layers(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return list(cache)


def prefix_loss(model, tokens, min_shared=16):
    """Plain prefix sharing: the batch's longest common prefix runs once, its keys and values
    are expanded to every row, the rest runs as a batch. Exact; one prefix per batch."""
    from transformers import DynamicCache
    B, L = tokens.shape[0], tokens.shape[1] - 1
    x_cpu = tokens[:, :-1]
    same = (x_cpu == x_cpu[:1]).all(0)
    lcp = L if bool(same.all()) else int((~same).nonzero()[0])
    if lcp < min_shared or lcp >= L:
        return unique_loss(model, tokens)
    dev = model.transformer.wte.weight.device
    x, y = x_cpu.to(dev), tokens[:, 1:].to(dev)
    out = model(input_ids=x[:1, :lcp], use_cache=True)
    cache = DynamicCache()
    for i, (k, v) in enumerate(_cache_layers(out.past_key_values)):
        cache.update(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1), i)
    pos = torch.arange(lcp, L, device=dev).expand(B, -1)
    tail = model(input_ids=x[:, lcp:], past_key_values=cache, position_ids=pos, use_cache=True).logits
    head = out.logits[0].float()
    s = B * F.cross_entropy(head[:lcp - 1], y[0, :lcp - 1], reduction="sum")
    s = s + F.cross_entropy(head[lcp - 1].expand(B, -1), y[:, lcp - 1], reduction="sum")
    s = s + F.cross_entropy(tail.flatten(0, 1).float(), y[:, lcp:].reshape(-1), reduction="sum")
    return s / (B * L), lcp + B * (L - lcp)


def dsc_loss(method):
    from dsc_core.causal import causal_loss_stats

    def f(model, tokens):
        loss, _, positions = causal_loss_stats(model, tokens, method)
        return loss, positions
    return f


# --------------------------------------------------------------------------- update methods
def make_update(name, model, lr):
    """Return (step(loss_fn, tokens) -> (loss value, positions), closer)."""
    params = list(model.parameters())
    stack = contextlib.ExitStack()

    def backward_then(after):
        def step(loss_fn, tokens):
            loss, pos = loss_fn(model, tokens)
            loss.backward()
            after()
            return loss.detach(), pos
        return step

    if name in ("torch_sgd", "torch_sgd_foreach"):
        kw = dict(fused=True) if name == "torch_sgd" else dict(foreach=True)
        opt = torch.optim.SGD(params, lr=lr, **kw)
        return backward_then(lambda: (opt.step(), opt.zero_grad(set_to_none=True))), stack
    if name in ("torch_adamw", "torch_adamw_amp"):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
        if name == "torch_adamw":
            return backward_then(lambda: (opt.step(), opt.zero_grad(set_to_none=True))), stack
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() and \
            torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

        def step(loss_fn, tokens):
            with torch.autocast("cuda", dtype=dtype):
                loss, pos = loss_fn(model, tokens)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            return loss.detach(), pos
        return step, stack
    if name in ("dsc_inbackward", "dsc_direct", "dsc_auto", "dsc_stream"):
        from dsc_core.sgd import select_update, sgd_step
        mode = {"inbackward": "in-backward", "stream": "direct-stream"}.get(name[4:], name[4:])
        if mode == "auto":
            mode = select_update(model, "auto", "sgd", ARGS.batch, ARGS.length)["update"]
        dsc = stack.enter_context(sgd_step(model, lr, mode))

        def step(loss_fn, tokens):
            loss, pos = loss_fn(model, tokens)
            dsc(loss)
            return loss.detach(), pos
        step.mode = mode
        return step, stack
    if name == "dsc_adamw":  # the package's own AdamW path (foreach=False)
        from dsc_core.sgd import training_step
        dsc = stack.enter_context(training_step(model, lr, "standard", "adamw"))

        def step(loss_fn, tokens):
            loss, pos = loss_fn(model, tokens)
            dsc(loss)
            return loss.detach(), pos
        return step, stack
    if name in ("dsc_stream_adafactor", "dsc_stream_guard"):
        from dsc_core.stream import SGD, Adafactor, stream_step
        rule = Adafactor() if name == "dsc_stream_adafactor" else SGD(max_change=3e-5)
        dsc = stack.enter_context(stream_step(model, lr, rule))

        def step(loss_fn, tokens):
            loss, pos = loss_fn(model, tokens)
            dsc(loss)
            return loss.detach(), pos
        return step, stack
    if name == "adalomo":  # same Adafactor statistics, fused in backward from each dense gradient
        from lomo_optim import AdaLomo
        opt = AdaLomo(model, lr=lr)

        def step(loss_fn, tokens):
            loss, pos = loss_fn(model, tokens)
            opt.fused_backward(loss, lr)
            return loss.detach(), pos
        return step, stack
    if name == "hf_adafactor":  # transformers Adafactor, dense gradients, the reference update
        from transformers.optimization import Adafactor
        opt = Adafactor(params, lr=lr, relative_step=False, scale_parameter=False, warmup_init=False)
        return backward_then(lambda: (opt.step(), opt.zero_grad(set_to_none=True))), stack
    if name == "lomo":
        from lomo_optim import Lomo
        opt = Lomo(model, lr=lr)

        def step(loss_fn, tokens):
            loss, pos = loss_fn(model, tokens)
            opt.fused_backward(loss, lr)
            return loss.detach(), pos
        return step, stack
    if name in ("optimi_sgd", "optimi_adamw"):
        import optimi
        cls = optimi.SGD if name == "optimi_sgd" else optimi.AdamW
        kw = {} if name == "optimi_sgd" else dict(weight_decay=0.01, decouple_lr=False)
        opt = cls(params, lr=lr, gradient_release=True, **kw)
        optimi.prepare_for_gradient_release(model, opt)
        stack.callback(optimi.remove_gradient_release, model)
        return backward_then(lambda: (opt.step(), opt.zero_grad())), stack
    raise ValueError(name)


UPDATE_METHODS = ["torch_sgd", "dsc_inbackward", "dsc_direct", "dsc_stream", "dsc_auto", "lomo", "optimi_sgd",
                  "torch_adamw", "torch_adamw_amp", "dsc_adamw", "optimi_adamw",
                  "hf_adafactor", "adalomo", "dsc_stream_adafactor", "dsc_stream_guard"]
INPUT_METHODS = {"all_rows": plain_loss, "torch_unique": unique_loss, "dsc_grouped": dsc_loss("grouped"),
                 "dsc_adaptive": dsc_loss("adaptive"), "plain_prefix": prefix_loss,
                 "dsc_prefix": dsc_loss("prefix")}
LR = {"sgd": 5e-5, "adamw": 5e-5}  # --sgd-lr / --adamw-lr override


@torch.no_grad()
def held_out(model, val, chunk):
    total = n = 0
    for i in range(0, len(val), chunk):
        loss, pos = plain_loss(model, val[i:i + chunk])
        total += loss.item() * pos; n += pos
    return total / n


def run_one(base, part, method, batches, val, seed, args):
    model = copy.deepcopy(base).cuda().eval()
    if method.endswith("_bf16"):  # bfloat16 weights without an fp32 copy
        model = model.to(torch.bfloat16)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    if part == "update":
        upd, loss_fn = method, plain_loss
    else:
        upd, loss_fn = "torch_adamw", INPUT_METHODS[method]
    lr = LR["adamw" if "adamw" in upd else "sgd"]
    upd = upd.removesuffix("_bf16")
    err = None
    times, losses, positions = [], [], []
    try:
        step, stack = make_update(upd, model, lr)
        with stack:
            for i, tokens in enumerate(batches):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                loss, pos = step(loss_fn, tokens)
                torch.cuda.synchronize(); dt = time.perf_counter() - t0
                losses.append(float(loss)); positions.append(int(pos))
                if i >= args.warm:
                    times.append(dt)
        peak = torch.cuda.max_memory_allocated()
        val_loss = held_out(model, val, args.batch)
    except torch.cuda.OutOfMemoryError as e:
        err, peak, val_loss = "OOM", torch.cuda.max_memory_allocated(), None
    except Exception as e:  # recorded, the next method still runs
        import traceback
        err, peak, val_loss = traceback.format_exc()[-1500:], torch.cuda.max_memory_allocated(), None
    targets = args.batch * args.length
    del model
    gc.collect(); torch.cuda.empty_cache()
    t = sorted(times)
    med = t[len(t) // 2] if t else None
    return dict(part=part, method=method, update=upd, seed=seed, lr=lr, error=err,
                step_s=times, median_step_s=med, tokens_per_s=targets / med if med else None,
                peak_bytes=peak, weight_bytes=weights, train_loss=losses, positions=positions,
                targets_per_step=targets, val_loss=val_loss, batch=args.batch, length=args.length,
                mode=getattr(step, "mode", None) if err is None else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("update", "input"), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--val-rows", type=int, default=32)
    p.add_argument("--revisions", type=int, default=40)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true", help="tiny random GPT-2 on local files")
    p.add_argument("--full-config", action="store_true",
                   help="with --smoke: full GPT-2 small shape, random weights, byte tokens")
    p.add_argument("--mirror", help="also append results, base64, to this log")
    p.add_argument("--sgd-lr", type=float, default=LR["sgd"])
    p.add_argument("--workloads", nargs="+", help="only these workloads (default: all of the part)")
    p.add_argument("--adamw-lr", type=float, default=LR["adamw"])
    global ARGS, MIRROR
    args = ARGS = p.parse_args()
    MIRROR = args.mirror
    LR.update(sgd=args.sgd_lr, adamw=args.adamw_lr)
    from transformers import GPT2Config, GPT2LMHeadModel
    if args.smoke:
        tok = Bytes()
        cfg = GPT2Config() if args.full_config else \
            GPT2Config(vocab_size=257, n_positions=512, n_embd=128, n_layer=2, n_head=4)
        cfg._attn_implementation = "sdpa"
        base = GPT2LMHeadModel(cfg)
    else:
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
        base = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="sdpa")
    base.eval()
    data = build_data(args, tok)
    methods = args.methods or (UPDATE_METHODS if args.part == "update" else list(INPUT_METHODS))
    import transformers
    env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               transformers=transformers.__version__, smoke=args.smoke)
    log(json.dumps(env))
    for si, seed in enumerate(args.seeds):
        loads = workloads(args.part, data, args, seed)
        order = methods if si % 2 == 0 else methods[::-1]
        for wname, (batches, val) in loads.items():
            for m in order:
                r = run_one(base, args.part, m, batches, val, seed, args)
                r.update(workload=wname, **env)
                with open(args.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                mirror_result(r)
                log(f"{args.part} {wname:10s} {m:15s} seed {seed} "
                    f"step {r['median_step_s'] and round(r['median_step_s'], 4)} s "
                    f"tok/s {r['tokens_per_s'] and round(r['tokens_per_s'])} "
                    f"peak {r['peak_bytes'] / 2**20:.0f} MiB val {r['val_loss'] and round(r['val_loss'], 5)} "
                    f"pos {sum(r['positions']) / max(len(r['positions']), 1):.0f} "
                    f"err {(r['error'] or '')[-200:]}")
    log("DONE")


ARGS = None
if __name__ == "__main__":
    main()
