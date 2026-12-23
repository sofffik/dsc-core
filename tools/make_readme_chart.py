"""Write docs/grpo-memory-{light,dark}.svg, the animated README chart, from the measured GRPO run.

python tools/make_readme_chart.py   (reads benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl and
                                     laptop-rtx4050-grpo-microbatch.jsonl, the usual trainer with micro-batches)

Each row is a meter: the grey track is the whole 6 GiB card, the fill is one step's peak memory. The SVGs animate
with SMIL (GitHub shows them through <img>, no scripts), end on the final frame, and come in a light and a dark
version for the README's <picture> element, which GitHub switches with the viewer's theme.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl"
MB1 = ROOT / "benchmarks/gpu/results/laptop-rtx4050-grpo-microbatch.jsonl"
CARD = 6.0  # GiB, RTX 4050 Laptop
ROWS = [("torch_adamw_bf16", "AdamW", False), ("torch_sgd_bf16", "SGD", False), ("adalomo_bf16", "AdaLomo", False),
        ("lomo_bf16", "LOMO", False),
        ("dsc_stream_adafactor_bf16", "Streamed Adafactor", True), ("dsc_stream_bf16", "direct-stream SGD", True)]
USUAL = [("torch_adamw_bf16", "AdamW"), ("torch_sgd_bf16", "SGD")]
THEMES = {  # GitHub neutrals; accent and critical are validated slots (dataviz palette check, both surfaces)
    "light": dict(text="#1f2328", muted="#59636e", faint="#818b98", track="#eff2f5", other="#afb8c1",
                  accent="#257de0", oom="#d03b3b", oom_ink="#ffffff"),
    "dark": dict(text="#f0f6fc", muted="#9198a1", faint="#656c76", track="#21262d", other="#4a535d",
                 accent="#338ced", oom="#eb6263", oom_ink="#0d1117"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"


def load():
    runs = {}
    for line in RAW.read_text().splitlines():
        r = json.loads(line)
        if r.get("size") == "0.5B" and "method" in r:
            runs[(r["layout"], r["method"])] = None if r.get("oom") else r["peak_bytes"] / 2 ** 30
    for line in MB1.read_text().splitlines():
        r = json.loads(line)
        if r.get("layout") == "separate_mb1":
            runs[("separate_mb1", r["method"])] = r["peak_bytes"] / 2 ** 30
        elif r.get("layout") == "shared" and "peak_bytes" in r:
            runs.setdefault(("shared", r["method"]), r["peak_bytes"] / 2 ** 30)
    return runs


def grow(w, begin, dur=0.9):
    return (f'<animate attributeName="width" values="0;{w:.1f}" dur="{dur}s" begin="{begin:.2f}s" fill="freeze" '
            'calcMode="spline" keyTimes="0;1" keySplines="0.22 1 0.36 1"/>')


def appear(begin):
    return f'<animate attributeName="opacity" values="0;1" dur="0.35s" begin="{begin:.2f}s" fill="freeze"/>'


def svg(runs, c):
    W, x0, x1, xv, bar = 880, 232, 712, 856, 12
    unit = (x1 - x0) / CARD
    o = []
    add = o.append

    def track(y):
        add(f'<rect x="{x0}" y="{y - bar / 2}" width="{x1 - x0}" height="{bar}" rx="{bar / 2}" fill="{c["track"]}"/>')

    def header(y, text, note):
        add(f'<text x="24" y="{y}" font-size="11.5" font-weight="600" letter-spacing="0.06em" fill="{c["muted"]}">'
            f'{text}<tspan font-weight="400" letter-spacing="0" fill="{c["faint"]}" dx="10">{note}</tspan></text>')

    add(f'<text x="24" y="38" font-size="20" font-weight="600" fill="{c["text"]}">'
        'One GRPO step on a 6 GB laptop GPU</text>')
    add(f'<text x="24" y="62" font-size="13" fill="{c["muted"]}">Peak memory \u00b7 Qwen2.5-0.5B shape, bf16 \u00b7 '
        'prompt 2,048 tokens + 8 completions \u00d7 256 \u00b7 gradient checkpointing \u00b7 RTX 4050 Laptop</text>')

    header(108, "USUAL TRAINER", "one sequence per micro-batch, gradients accumulated \u00b7 18,432 positions")
    for i, (method, label) in enumerate(USUAL):
        y = 134 + 30 * i
        gb = runs[("separate_mb1", method)]
        add(f'<text x="24" y="{y + 4.5}" font-size="14" fill="{c["text"]}">{label}</text>')
        track(y)
        add(f'<rect x="{x0}" y="{y - bar / 2}" width="0" height="{bar}" rx="{bar / 2}" fill="{c["other"]}">'
            f'{grow(gb * unit, 0.2 + 0.12 * i)}</rect>')
        add(f'<text x="{xv}" y="{y + 4.5}" font-size="14" text-anchor="end" font-variant-numeric="tabular-nums" '
            f'fill="{c["text"]}" opacity="0">{gb:.2f} GiB{appear(0.9 + 0.12 * i)}</text>')

    header(216, "WITH THE DSC CORE SHARED PROMPT", "prompt once + 8 completions \u00b7 4,096 positions")
    sgd = runs[("separate_mb1", "torch_sgd_bf16")]
    for i, (method, label, ours) in enumerate(ROWS):
        y = 244 + 36 * i
        gb = runs[("shared", method)]
        weight = 600 if ours else 400
        tag = f'<tspan fill="{c["muted"]}" font-weight="400" font-size="12" dx="6">DSC</tspan>' if ours else ""
        add(f'<text x="24" y="{y + 4.5}" font-size="14" font-weight="{weight}" fill="{c["text"]}">{label}{tag}</text>')
        track(y)
        start = 1.5 + 0.12 * i
        add(f'<rect x="{x0}" y="{y - bar / 2}" width="0" height="{bar}" rx="{bar / 2}" '
            f'fill="{c["accent"] if ours else c["other"]}">{grow(gb * unit, start)}</rect>')
        add(f'<text x="{xv}" y="{y + 4.5}" font-size="14" font-weight="{weight}" text-anchor="end" '
            f'font-variant-numeric="tabular-nums" fill="{c["text"]}" opacity="0">{gb:.2f} GiB{appear(start + 0.7)}'
            '</text>')
    best = runs[("shared", "dsc_stream_bf16")]
    yb = 244 + 36 * len(ROWS) - 8
    for gb, text, anchor in ((0, "0", "start"), (CARD, "6 GiB card", "end")):
        add(f'<text x="{x0 + gb * unit:.1f}" y="{yb + 10}" font-size="11" fill="{c["faint"]}" '
            f'text-anchor="{anchor}">{text}</text>')
    add(f'<text x="{x0 + best * unit - 5:.1f}" y="{yb + 10}" font-size="11.5" font-weight="600" fill="{c["muted"]}" '
        f'text-anchor="start" opacity="0">\u2191 {sgd / best:.1f}\u00d7 less than SGD in the usual trainer'
        f'<tspan x="{x0 + best * unit + 7:.1f}" dy="15" font-weight="400">prompt sharing {sgd:.2f} \u2192 '
        f'{runs[("shared", "torch_sgd_bf16")]:.2f} GiB, streaming \u2192 {best:.2f} GiB</tspan>'
        f'{appear(2.9)}</text>')
    H = yb + 60
    add(f'<text x="24" y="{H - 12}" font-size="11" fill="{c["faint"]}">Track = the whole 6 GiB card. Measured run, '
        'random weights of the stated shape; shared-prompt log-probs and gradients equal separate sequences.</text>')
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'font-family="{FONT}" role="img" aria-label="Peak GPU memory of one GRPO step, in GiB. Usual trainer, '
            f'one sequence per micro-batch with gradients accumulated: AdamW '
            f'{runs[("separate_mb1", "torch_adamw_bf16")]:.2f}, SGD {sgd:.2f}. With the DSC Core shared prompt: '
            f'AdamW {runs[("shared", "torch_adamw_bf16")]:.2f}, SGD {runs[("shared", "torch_sgd_bf16")]:.2f}, AdaLomo {runs[("shared", "adalomo_bf16")]:.2f}, '
            f'LOMO {runs[("shared", "lomo_bf16")]:.2f}, streamed Adafactor '
            f'{runs[("shared", "dsc_stream_adafactor_bf16")]:.2f}, direct-stream SGD {best:.2f}.">')
    return "\n".join([head, *o, "</svg>", ""])


def main():
    runs = load()
    for name, colors in THEMES.items():
        out = ROOT / f"docs/grpo-memory-{name}.svg"
        out.write_text(svg(runs, colors), encoding="utf-8")
        print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
