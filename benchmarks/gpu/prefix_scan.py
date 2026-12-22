"""CPU count: how many training tokens repeat across samples that share a beginning, on real open data.

For each dataset the samples are built the way a training pipeline would build them, each cut to its first
`cap` tokens (2k / 4k / 8k, GPT-2 tokenizer), and grouped where sharing is possible:
  oasst1        every root-to-leaf thread of a conversation tree is a sample; group = tree (sibling replies branch)
  ultrafeedback prompt + each of its 4 completions is a sample; group = prompt (an RL-style group of 4)
  agent         every assistant turn of a trajectory is a sample holding the whole history before it
                (per-call samples, as in agent RL); group = trajectory. Also reported: whether each call's text
                extends the previous one, in which case ONE sequence with a loss mask already removes all repeats.
repeated = 1 - (distinct tokens of the group's prefix tree) / (tokens of all its samples).
Run on Colab (datasets are downloaded there). Prints one JSON line per dataset and cap.
"""
import argparse
import json
import random
import sys

CAPS = (2048, 4096, 8192)


MIRROR = None


def log(*a):
    line = " ".join(map(str, a))
    print(line, flush=True)
    if MIRROR:
        with open(MIRROR, "a") as f:
            f.write(line + "\n")


def license_of(repo):
    from huggingface_hub import dataset_info
    try:
        cd = dataset_info(repo).card_data
        return (cd or {}).get("license") if isinstance(cd, dict) else getattr(cd, "license", None)
    except Exception as e:  # noqa: BLE001
        return f"unknown ({type(e).__name__})"


def frames(repo, limit_files=4):
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(repo, repo_type="dataset")
             if f.endswith((".parquet", ".jsonl", ".json")) and "test" not in f.lower()]
    files.sort(key=lambda f: (not f.endswith(".parquet"), f))
    for f in files[:limit_files]:
        p = hf_hub_download(repo, f, repo_type="dataset")
        yield f, (pd.read_parquet(p) if f.endswith(".parquet") else pd.read_json(p, lines=f.endswith(".jsonl")))


def trie_tokens(samples):
    nodes = set()
    for s in samples:
        parent = -1
        for t in s:
            key = (parent, t)
            nodes.add(key)
            parent = hash(key)
    return len(nodes)


def measure(name, groups, enc, extra=None):
    """groups: list of lists of sample texts."""
    toks = [[enc(t) for t in g] for g in groups]
    for cap in CAPS:
        total = shared = 0
        for g in toks:
            cut = [s[:cap] for s in g]
            total += sum(map(len, cut))
            shared += trie_tokens(cut)
        r = dict(dataset=name, cap=cap, groups=len(toks), samples=sum(map(len, toks)), tokens=total,
                 distinct=shared, repeated=1 - shared / total if total else None)
        if extra:
            r.update(extra)
        log(json.dumps(r))


def oasst(n):
    repo = "OpenAssistant/oasst1"
    lic = license_of(repo)
    rows = []
    for f, df in frames(repo):
        if "train" in f:
            rows.append(df)
    import pandas as pd
    df = pd.concat(rows)
    df = df[df["lang"] == "en"]
    kids, text, role = {}, {}, {}
    roots = []
    for r in df.itertuples():
        text[r.message_id], role[r.message_id] = r.text, r.role
        if r.parent_id is None or r.parent_id != r.parent_id:
            roots.append(r.message_id)
        else:
            kids.setdefault(r.parent_id, []).append(r.message_id)
    random.Random(0).shuffle(roots)
    groups = []
    for root in roots[:n]:
        threads, stack = [], [(root, "")]
        while stack:
            m, acc = stack.pop()
            acc = acc + ("User: " if role[m] == "prompter" else "Assistant: ") + text[m] + "\n\n"
            if m in kids:
                stack.extend((k, acc) for k in kids[m])
            else:
                threads.append(acc)
        if len(threads) > 1:
            groups.append(threads)
    return groups, dict(license=lic, note="trees with >1 thread only")


def ultrafeedback(n):
    repo = "openbmb/UltraFeedback"
    lic = license_of(repo)
    groups = []
    for _, df in frames(repo, 1):
        for r in df.head(n).itertuples():
            comps = [c.get("response", "") for c in r.completions] if len(r.completions) else []
            if len(comps) > 1:
                groups.append([f"User: {r.instruction}\n\nAssistant: {c}" for c in comps])
    return groups, dict(license=lic)


def agent(repo, n):
    lic = license_of(repo)
    groups, extends = [], [0, 0]
    for _, df in frames(repo, 2):
        col = next((c for c in df.columns if c in ("messages", "conversations", "trajectory", "conversation")), None)
        if col is None:
            log(json.dumps(dict(dataset=repo, error=f"no message column in {list(df.columns)[:12]}")))
            return [], dict(license=lic)
        for msgs in df[col].head(n):
            msgs = list(msgs)
            hist, samples = "", []
            for m in msgs:
                m = dict(m)
                role = m.get("role") or m.get("from") or "?"
                content = m.get("content") or m.get("value") or ""
                if not isinstance(content, str):
                    content = json.dumps(content, default=str)
                if role in ("assistant", "gpt"):
                    samples.append(hist + f"{role}: {content}\n\n")
                hist += f"{role}: {content}\n\n"
            if len(samples) > 1:
                for a, b in zip(samples, samples[1:]):
                    extends[0] += b.startswith(a)
                    extends[1] += 1
                groups.append(samples)
        if len(groups) >= n:
            break
    return groups[:n], dict(license=lic, calls_extend_previous=f"{extends[0]}/{extends[1]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", type=int, default=2000)
    p.add_argument("--agents", nargs="*", default=["SWE-Gym/OpenHands-SFT-Trajectories",
                                                   "nebius/SWE-agent-trajectories"])
    p.add_argument("--out")
    p.add_argument("--mirror")
    p.add_argument("--data-dir")
    a = p.parse_args()
    global MIRROR
    MIRROR = a.mirror
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    tok.model_max_length = 10 ** 9
    enc = lambda t: tok.encode(t)
    jobs = [("oasst1", lambda: oasst(a.groups)), ("ultrafeedback", lambda: ultrafeedback(a.groups))]
    jobs += [(r, (lambda r=r: agent(r, a.groups // 4))) for r in a.agents]
    for name, build in jobs:
        try:
            groups, extra = build()
            log(json.dumps(dict(dataset=name, built_groups=len(groups), **extra)))
            if groups:
                measure(name, groups, enc, extra)
        except Exception as e:  # noqa: BLE001  one dataset failing must not stop the others
            log(json.dumps(dict(dataset=name, error=f"{type(e).__name__}: {str(e)[:300]}")))
    log("SCAN DONE")


if __name__ == "__main__":
    sys.exit(main())
