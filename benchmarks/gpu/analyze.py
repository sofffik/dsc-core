"""Decode the results carried home in Colab runner logs and summarise them.

python analyze.py LOG_OR_JSONL... [--jsonl out.jsonl]
Per workload and method: median step time over seeds, paired time ratio against the reference method
(same seed, same batches), wins, peak memory, held-out loss and the largest per-step training-loss gap.
"""
import argparse
import base64
import json
import statistics as st
import zlib
from collections import defaultdict

REF = {"update": "torch_sgd", "input": "all_rows"}


def load(paths):
    rows = []
    for p in paths:
        for line in open(p, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line.startswith("R "):
                rows.append(json.loads(zlib.decompress(base64.b64decode(line[2:]))))
            elif line.startswith("{") and '"method"' in line or '"mode"' in line and line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def summary(rows):
    out = []
    bench = [r for r in rows if r.get("part")]
    for part in ("update", "input"):
        g = defaultdict(dict)
        for r in bench:
            if r["part"] == part:
                g[(r["workload"], r["method"])][r["seed"]] = r
        for wl in sorted({k[0] for k in g}):
            ref = g.get((wl, REF[part]), {})
            out.append(f"\n## {part} / {wl}  (reference {REF[part]})")
            out.append("| method | median step s | tokens/s | time vs ref (paired) | faster in | peak MiB | held-out | max loss gap vs ref | positions/step |")
            out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for (w, m), seeds in sorted(g.items(), key=lambda kv: kv[0][1]):
                if w != wl:
                    continue
                ok = [r for r in seeds.values() if not r["error"]]
                if not ok:
                    errs = {(r["error"] or "")[-60:] for r in seeds.values()}
                    out.append(f"| {m} | error: {errs} |"); continue
                med = st.median(r["median_step_s"] for r in ok)
                ratios, gaps = [], []
                for s, r in seeds.items():
                    if s in ref and not r["error"] and not ref[s]["error"]:
                        ratios.append(r["median_step_s"] / ref[s]["median_step_s"])
                        gaps.append(max(abs(a - b) for a, b in zip(r["train_loss"], ref[s]["train_loss"])))
                ratio = f"{st.median(ratios):.3f}" if ratios else "-"
                wins = f"{sum(x < 1 for x in ratios)}/{len(ratios)}" if ratios else "-"
                peak = st.median(r["peak_bytes"] for r in ok) / 2**20
                val = st.median(r["val_loss"] for r in ok)
                pos = st.median(sum(r["positions"]) / len(r["positions"]) for r in ok)
                gap = f"{max(gaps):.1e}" if gaps else "-"
                tps = st.median(r["tokens_per_s"] for r in ok)
                out.append(f"| {m} | {med:.4f} | {tps:.0f} | {ratio} | {wins} | {peak:.0f} | {val:.4f} | {gap} | {pos:.0f} |")
    light = [r for r in rows if r.get("kind") == "light"]
    if light:
        out.append("\n## DSC Light on GPT-2 small (final held-out loss; paired against AdamW at the same lr and seed)")
        out.append("| mode | lr | seeds | median final | vs adamw same lr (median %) | better in | median step s | peak MiB |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        g = defaultdict(dict)
        for r in light:
            g[(r["workload"], r["mode"], r["lr"])][r["seed"]] = r
        for (wl, mode, lr), seeds in sorted(g.items()):
            ref = g.get((wl, "adamw", lr), {})
            d = [100 * (r["final"] / ref[s]["final"] - 1) for s, r in seeds.items() if s in ref and r["final"] and ref[s]["final"]]
            out.append(f"| {wl} {mode} | {lr:g} | {len(seeds)} | {st.median(r['final'] for r in seeds.values() if r['final']):.4f} | "
                       f"{st.median(d):+.2f} | {sum(x < 0 for x in d)}/{len(d)} | "
                       f"{st.median(r['median_step_s'] for r in seeds.values()):.4f} | "
                       f"{st.median(r['peak_bytes'] for r in seeds.values()) / 2**20:.0f} |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--jsonl")
    a = p.parse_args()
    rows = load(a.paths)
    if a.jsonl:
        with open(a.jsonl, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} runs")
    print(summary(rows))


if __name__ == "__main__":
    main()
