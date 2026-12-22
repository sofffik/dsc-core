"""Write docs/grpo-memory-{light,dark}.svg, the animated README chart, from the measured GRPO run.

python tools/make_readme_chart.py   (reads benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl)

Each row is a meter: the grey track is the whole 6 GB card, the fill is one step's peak memory. The SVGs animate
with SMIL (GitHub shows them through <img>, no scripts), end on the final frame, and come in a light and a dark
version for the README's <picture> element, which GitHub switches with the viewer's theme.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl"
CARD = 6.0  # GB, RTX 4050 Laptop
ROWS = [("torch_adamw_bf16", "AdamW", False), ("adalomo_bf16", "AdaLomo", False), ("lomo_bf16", "LOMO", False),
        ("dsc_stream_adafactor_bf16", "Streamed Adafactor", True), ("dsc_stream_bf16", "direct-stream SGD", True)]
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
    assert all(runs.get(("separate", m), "missing") is None for m, _, _ in ROWS), "separate rows must all be OOM"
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

    header(108, "USUAL TRAINER", "8 separate sequences \u00b7 18,432 positions")
    y = 134
    add(f'<text x="24" y="{y + 4.5}" font-size="14" fill="{c["text"]}">Any optimizer</text>')
    track(y)
    add(f'<rect x="{x0}" y="{y - bar / 2}" width="0" height="{bar}" rx="{bar / 2}" fill="{c["oom"]}">'
        f'{grow(x1 - x0, 0.2, 1.1)}</rect>')
    add(f'<g opacity="0">{appear(1.25)}'
        f'<circle cx="{xv - 116}" cy="{y}" r="7" fill="{c["oom"]}"/>'
        f'<path d="M{xv - 118.5} {y - 2.5}l5 5m0 -5l-5 5" stroke="{c["oom_ink"]}" stroke-width="1.6" '
        'stroke-linecap="round"/>'
        f'<text x="{xv}" y="{y + 4.5}" font-size="14" font-weight="600" text-anchor="end" fill="{c["text"]}">'
        'out of memory</text></g>')

    header(186, "WITH THE DSC CORE SHARED PROMPT", "prompt once + 8 completions \u00b7 4,096 positions")
    adamw = runs[("shared", "torch_adamw_bf16")]
    for i, (method, label, ours) in enumerate(ROWS):
        y = 214 + 36 * i
        gb = runs[("shared", method)]
        weight = 600 if ours else 400
        tag = f'<tspan fill="{c["muted"]}" font-weight="400" font-size="12" dx="6">DSC</tspan>' if ours else ""
        add(f'<text x="24" y="{y + 4.5}" font-size="14" font-weight="{weight}" fill="{c["text"]}">{label}{tag}</text>')
        track(y)
        start = 1.5 + 0.12 * i
        add(f'<rect x="{x0}" y="{y - bar / 2}" width="0" height="{bar}" rx="{bar / 2}" '
            f'fill="{c["accent"] if ours else c["other"]}">{grow(gb * unit, start)}</rect>')
        add(f'<text x="{xv}" y="{y + 4.5}" font-size="14" font-weight="{weight}" text-anchor="end" '
            f'font-variant-numeric="tabular-nums" fill="{c["text"]}" opacity="0">{gb:.2f} GB{appear(start + 0.7)}'
            '</text>')
    best = runs[("shared", "dsc_stream_bf16")]
    yb = 214 + 36 * len(ROWS) - 8
    for gb, text, anchor in ((0, "0", "start"), (CARD, "6 GB card", "end")):
        add(f'<text x="{x0 + gb * unit:.1f}" y="{yb + 10}" font-size="11" fill="{c["faint"]}" '
            f'text-anchor="{anchor}">{text}</text>')
    add(f'<text x="{x0 + best * unit:.1f}" y="{yb + 10}" font-size="11.5" font-weight="600" fill="{c["muted"]}" '
        f'text-anchor="middle" opacity="0">\u2191 {adamw / best:.1f}\u00d7 less than AdamW{appear(2.9)}</text>')
    H = yb + 46
    add(f'<text x="24" y="{H - 12}" font-size="11" fill="{c["faint"]}">Track = the whole 6 GB card. Measured run, '
        'random weights of the stated shape; shared-prompt log-probs and gradients equal separate sequences.</text>')
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'font-family="{FONT}" role="img" aria-label="Peak GPU memory of one GRPO step. Usual trainer: out of '
            f'memory with every optimizer. With the DSC Core shared prompt: AdamW {adamw:.2f} GB, AdaLomo '
            f'{runs[("shared", "adalomo_bf16")]:.2f}, LOMO {runs[("shared", "lomo_bf16")]:.2f}, streamed Adafactor '
            f'{runs[("shared", "dsc_stream_adafactor_bf16")]:.2f}, direct-stream SGD {best:.2f} GB.">')
    return "\n".join([head, *o, "</svg>", ""])


def main():
    runs = load()
    for name, colors in THEMES.items():
        out = ROOT / f"docs/grpo-memory-{name}.svg"
        out.write_text(svg(runs, colors), encoding="utf-8")
        print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
