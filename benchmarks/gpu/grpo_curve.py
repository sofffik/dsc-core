"""Does a GRPO run train as well with DSC Core's streamed updates as with AdamW? (reward / accuracy curves)

Real Qwen2.5-0.5B-Instruct on a verifiable task: "What is a * b?" for two-digit a, b, reward 1 for the exact
product. Every run uses the same shared-prompt log-probabilities (all prompts of a step in one
dsc_core.shared_prefix.batch_logprobs call, so the streamed runs hold no weight-sized buffer), the same problems
and the same sampling seed; only the update differs:

  adamw      torch AdamW (fused), weight gradients stored
  sgd        dsc_core.stream.stream_step: exact SGD inside the backward pass, no weight gradient stored;
             sgd:lr@c adds SGD(max_change=c), the per-layer step guard
  adafactor  the same with dsc_core.stream.Adafactor (no momentum)

On-policy GRPO without a KL term: per prompt, 8 sampled completions, advantage = (reward - group mean) / group
std, loss = -mean over completions of advantage x mean token log-prob. Greedy accuracy on held-out problems is
measured every --eval-every steps. fp32 weights (a T4 has no bfloat16 arithmetic).

python grpo_curve.py --runs adamw:3e-6 adafactor:3e-6 sgd:0.1 --steps 500 --out curve.jsonl
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dsc_core.shared_prefix import batch_logprobs  # noqa: E402
from dsc_core.stream import SGD, Adafactor, stream_step  # noqa: E402

NUM = re.compile(r"-?\d[\d,]*")


def problems(seed, n, exclude=()):
    rng = random.Random(seed)
    exclude, out = set(exclude), []
    while len(out) < n:
        pair = (rng.randint(10, 99), rng.randint(10, 99))
        if pair not in exclude:
            out.append(pair)
    return out


def reward(text, a, b):
    m = NUM.search(text)
    return float(m is not None and m.group(0).replace(",", "") == str(a * b))


class Task:
    def __init__(self, tok, dev):
        self.tok, self.dev = tok, dev

    def ids(self, a, b):
        msg = [{"role": "user", "content": f"What is {a} * {b}? Reply with the number only."}]
        return self.tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt")[0]

    @torch.no_grad()
    def generate(self, model, items, k, max_new, sample):
        prompts = [self.ids(a, b) for a, b in items]
        width = max(len(p) for p in prompts)
        pad = self.tok.pad_token_id
        batch = torch.full((len(prompts), width), pad, dtype=torch.long)
        mask = torch.zeros_like(batch)
        for i, p in enumerate(prompts):  # left padding
            batch[i, width - len(p):], mask[i, width - len(p):] = p, 1
        out = model.generate(input_ids=batch.to(self.dev), attention_mask=mask.to(self.dev),
                             max_new_tokens=max_new, do_sample=sample, temperature=1.0 if sample else None,
                             top_p=1.0 if sample else None, top_k=0 if sample else None,
                             repetition_penalty=1.0,  # the model's generation config has 1.1: off-policy
                             num_return_sequences=k, pad_token_id=pad)
        return prompts, out[:, width:].cpu()

    def completion_mask(self, comp):
        eos = {self.tok.eos_token_id, self.tok.pad_token_id, *self.tok.convert_tokens_to_ids(["<|im_end|>"])}
        is_end = torch.zeros_like(comp, dtype=torch.bool)
        for e in eos:
            is_end |= comp == e
        before = torch.cumsum(is_end.int(), 1) - is_end.int()  # ends strictly before this token
        return (before == 0).float()  # tokens up to and including the first end


def accuracy(task, model, items, max_new):
    hits = 0
    for i in range(0, len(items), 100):
        chunk = items[i:i + 100]
        _, comp = task.generate(model, chunk, 1, max_new, sample=False)
        texts = task.tok.batch_decode(comp, skip_special_tokens=True)
        hits += sum(reward(t, a, b) for t, (a, b) in zip(texts, chunk))
    return hits / len(items)


def run(args, method, lr, log, cap=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    model.eval()  # dropout 0 in Qwen2.5; autograd stays on
    task = Task(tok, dev)
    train = problems(1, args.steps * args.prompts)
    held_out = problems(10_000, args.eval_n, exclude=train)  # never seen in training
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0, fused=True) \
        if method == "adamw" else None
    ada = Adafactor() if method == "adafactor" else (SGD(max_change=cap) if cap else None)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    base = dict(method=method, lr=lr, max_change=cap, model=args.model, prompts=args.prompts, group=args.group, seed=args.seed)
    acc = accuracy(task, model, held_out, args.max_new)
    log(dict(base, step=0, eval_acc=acc))
    window, times = [], []
    for step in range(1, args.steps + 1):
        items = train[(step - 1) * args.prompts:step * args.prompts]
        t0 = time.perf_counter()
        prompts, comp = task.generate(model, items, args.group, args.max_new, sample=True)
        texts = tok.batch_decode(comp, skip_special_tokens=True)
        r = torch.tensor([reward(t, a, b) for t, (a, b) in zip(texts, [x for x in items for _ in
                                                                         range(args.group)])])
        window.append(r.mean().item())
        r = r.view(len(items), args.group)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
        mask = task.completion_mask(comp).view(len(items), args.group, -1)
        comp = comp.view(len(items), args.group, -1)
        t1 = time.perf_counter()
        live = [i for i in range(len(items)) if adv[i].abs().sum() > 0]

        def loss_of():  # all prompts of the step in one forward pass
            total = 0.0
            for i, logp in zip(live, batch_logprobs(model, [(prompts[i], comp[i]) for i in live])):
                m = mask[i].to(dev)
                per_seq = (logp * m).sum(1) / m.sum(1).clamp(min=1)
                total = total - (adv[i].to(dev) * per_seq).mean() / len(items)
            return total
        if live:
            if opt is not None:
                loss = loss_of()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            else:
                with stream_step(model, lr, ada) as do:
                    loss = loss_of()
                    do(loss)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        times.append((t1 - t0, t2 - t1))
        if step % args.eval_every == 0 or step == args.steps:
            acc = accuracy(task, model, held_out, args.max_new)
            log(dict(base, step=step, eval_acc=acc, train_reward=sum(window) / len(window),
                     sample_s=round(sum(a for a, _ in times) / len(times), 3),
                     update_s=round(sum(b for _, b in times) / len(times), 3),
                     peak_bytes=torch.cuda.max_memory_allocated(),
                     clipped=(round(ada.clipped / max(ada.pieces, 1), 4) if cap else None)))
            window, times = [], []
    del model, opt
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--runs", nargs="+", required=True,
                   help="method:lr, method in adamw, sgd, adafactor; sgd:lr@max_change adds the step guard")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--prompts", type=int, default=4)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--max-new", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--mirror", help="also append result lines to this log")
    p.add_argument("--data-dir", help="unused (runner compatibility)")
    a = p.parse_args()
    info = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)

    def log(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        for path in filter(None, [a.out, a.mirror]):
            with open(path, "a") as f:
                f.write(("R " if path == a.mirror else "") + line + "\n")
    log(info)
    for spec in a.runs:
        method, rest = spec.split(":")
        lr, _, cap = rest.partition("@")
        assert method in ("adamw", "sgd", "adafactor"), method
        assert not cap or method == "sgd", spec
        run(a, method, float(lr), log, float(cap) if cap else None)


if __name__ == "__main__":
    main()
