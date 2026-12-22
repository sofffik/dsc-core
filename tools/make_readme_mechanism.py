"""Write docs/how-it-works-{light,dark}.svg: the looping README diagram of one GRPO step.

python tools/make_readme_mechanism.py

Left: the usual trainer copies the prompt into 8 sequences and keeps a weight gradient for every layer until the
optimizer step. Right: DSC Core runs the prompt once with 8 completions attached and updates each layer as soon as
its gradient exists, so no gradient is kept. The memory bars use the measured numbers
(benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl). SMIL animation, no scripts: GitHub plays it through <img>.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl"
CARD, T, LAYERS = 6.0, 7.0, 12  # GB card, seconds per loop, layers drawn
THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", faint="#818b98", panel="#f6f8fa", line="#d1d9e0",
                  track="#e6eaef", us="#8c959f", us_soft="#d1d9e0", ds="#257de0", ds_soft="#b6d4f6",
                  oom="#d03b3b", oom_ink="#ffffff"),
    "dark": dict(text="#f0f6fc", muted="#9198a1", faint="#656c76", panel="#151b23", line="#3d444d",
                 track="#262c36", us="#6e7781", us_soft="#3d444d", ds="#338ced", ds_soft="#1d3f66",
                 oom="#eb6263", oom_ink="#0d1117"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"


def anim(attr, values, times):
    return (f'<animate attributeName="{attr}" values="{";".join(map(str, values))}" '
            f'keyTimes="{";".join(f"{t:.3f}" for t in times)}" dur="{T}s" repeatCount="indefinite"/>')


def panel(c, px, ours, peak):
    o = []
    add = o.append
    W, top = 404, 84
    add(f'<rect x="{px}" y="{top}" width="{W}" height="248" rx="10" fill="{c["panel"]}" stroke="{c["line"]}"/>')
    title = "DSC CORE" if ours else "USUAL TRAINER"
    add(f'<text x="{px + 16}" y="{top + 26}" font-size="11.5" font-weight="600" letter-spacing="0.06em" '
        f'fill="{c["text"] if ours else c["muted"]}">{title}</text>')
    main, soft = (c["ds"], c["ds_soft"]) if ours else (c["us"], c["us_soft"])

    # inputs: prompt 96 px = 2,048 tokens, completion 12 px = 256 tokens, 8 rows
    rows = [top + 46 + 11 * i for i in range(8)]
    add(f'<g opacity="0">{anim("opacity", [0, 1, 1, 0], [0, 0.08, 0.95, 1])}')
    if ours:
        mid = (rows[0] + rows[-1]) / 2
        add(f'<rect x="{px + 16}" y="{mid}" width="96" height="8" rx="2" fill="{soft}"/>')
        for y in rows:
            add(f'<path d="M{px + 112} {mid + 4} C{px + 122} {mid + 4} {px + 120} {y + 4} {px + 130} {y + 4}" '
                f'fill="none" stroke="{c["line"]}" stroke-width="1"/>')
            add(f'<rect x="{px + 130}" y="{y}" width="12" height="8" rx="2" fill="{main}"/>')
    else:
        for y in rows:
            add(f'<rect x="{px + 16}" y="{y}" width="96" height="8" rx="2" fill="{soft}"/>'
                f'<rect x="{px + 114}" y="{y}" width="12" height="8" rx="2" fill="{main}"/>')
    add('</g>')
    cap = ("prompt once", "4,096 positions") if ours else ("prompt copied 8\u00d7", "18,432 positions")
    add(f'<text x="{px + 16}" y="{top + 150}" font-size="11.5" fill="{c["muted"]}">{cap[0]}'
        f'<tspan x="{px + 16}" dy="15" fill="{c["faint"]}">{cap[1]}</tspan></text>')

    # layers: weight box on top, gradient slot below; backward sweep runs from the last layer to the first
    lx = px + 212
    for k in range(LAYERS):
        x = lx + 15 * k
        add(f'<rect x="{x}" y="{top + 44}" width="11" height="40" rx="2" fill="{c["track"]}"/>')
        add(f'<rect x="{x}" y="{top + 90}" width="11" height="40" rx="2" fill="none" stroke="{c["track"]}"/>')
        t = 0.2 + 0.045 * (LAYERS - 1 - k)
        if ours:  # gradient appears, the layer is updated at once, the gradient is gone
            add(f'<rect x="{x}" y="{top + 90}" width="11" height="40" rx="2" fill="{main}" opacity="0">'
                f'{anim("opacity", [0, 0, 1, 0, 0], [0, t, t + 0.012, t + 0.07, 1])}</rect>')
            add(f'<rect x="{x}" y="{top + 44}" width="11" height="40" rx="2" fill="{main}" opacity="0">'
                f'{anim("opacity", [0, 0, 0.9, 0, 0], [0, t + 0.012, t + 0.03, t + 0.1, 1])}</rect>')
        else:  # gradients pile up; one optimizer step at the end, then zero_grad
            add(f'<rect x="{x}" y="{top + 90}" width="11" height="40" rx="2" fill="{main}" opacity="0">'
                f'{anim("opacity", [0, 0, 1, 1, 0, 0], [0, t, t + 0.015, 0.84, 0.87, 1])}</rect>')
            add(f'<rect x="{x}" y="{top + 44}" width="11" height="40" rx="2" fill="{main}" opacity="0">'
                f'{anim("opacity", [0, 0, 0.9, 0, 0], [0, 0.76, 0.78, 0.86, 1])}</rect>')
    add(f'<text x="{lx - 6}" y="{top + 68}" font-size="10.5" fill="{c["faint"]}" text-anchor="end">weights</text>')
    add(f'<text x="{lx - 6}" y="{top + 114}" font-size="10.5" fill="{c["faint"]}" text-anchor="end">grads</text>')
    cap = (("each layer updated", "as soon as its gradient exists") if ours
           else ("every gradient kept", "until the optimizer step"))
    add(f'<text x="{lx}" y="{top + 150}" font-size="11.5" fill="{c["muted"]}">{cap[0]}'
        f'<tspan x="{lx}" dy="15" fill="{c["faint"]}">{cap[1]}</tspan></text>')

    # peak memory against the 6 GB card
    y, x0, x1 = top + 210, px + 16, px + 268
    add(f'<text x="{x0}" y="{y - 14}" font-size="11.5" fill="{c["muted"]}">Peak memory, 6 GB card</text>')
    add(f'<rect x="{x0}" y="{y - 5}" width="{x1 - x0}" height="10" rx="5" fill="{c["track"]}"/>')
    w = (x1 - x0) * (min(peak, CARD) / CARD if peak else 1)
    fill = main if peak else c["oom"]
    add(f'<rect x="{x0}" y="{y - 5}" width="0" height="10" rx="5" fill="{fill}">'
        f'{anim("width", [0, 0, round(w, 1), round(w, 1), 0], [0, 0.18, 0.72, 0.95, 1])}</rect>')
    label = (f'<text x="{px + W - 16}" y="{y + 5}" font-size="14" font-weight="600" text-anchor="end" '
             f'fill="{c["text"]}">' + (f"{peak:.2f} GB" if peak else "out of memory") + "</text>")
    if not peak:
        label = (f'<circle cx="{px + W - 126}" cy="{y}" r="6.5" fill="{c["oom"]}"/>'
                 f'<path d="M{px + W - 128.3} {y - 2.3}l4.6 4.6m0 -4.6l-4.6 4.6" stroke="{c["oom_ink"]}" '
                 'stroke-width="1.5" stroke-linecap="round"/>' + label)
    add(f'<g opacity="0">{anim("opacity", [0, 0, 1, 1, 0], [0, 0.7, 0.74, 0.95, 1])}{label}</g>')
    return o


def main():
    runs = {}
    for line in RAW.read_text().splitlines():
        r = json.loads(line)
        if r.get("size") == "0.5B" and "method" in r:
            runs[(r["layout"], r["method"])] = None if r.get("oom") else r["peak_bytes"] / 2 ** 30
    assert runs[("separate", "torch_adamw_bf16")] is None and runs[("separate", "dsc_stream_bf16")] is None
    best = runs[("shared", "dsc_stream_bf16")]
    W, H = 880, 372
    for name, c in THEMES.items():
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             f'font-family="{FONT}" role="img" aria-label="One GRPO step. Usual trainer: the prompt is copied into '
             '8 sequences and every weight gradient is kept until the optimizer step; out of memory on a 6 GB card. '
             'DSC Core: the prompt runs once with 8 completions attached and each layer is updated as soon as its '
             f'gradient exists; {best:.2f} GB.">',
             f'<text x="24" y="36" font-size="20" font-weight="600" fill="{c["text"]}">How one GRPO step fits</text>',
             f'<text x="24" y="60" font-size="13" fill="{c["muted"]}">Prompt 2,048 tokens + 8 completions \u00d7 256 '
             '\u00b7 Qwen2.5-0.5B shape, bf16 \u00b7 same log-probs and gradients on both sides</text>']
        o += panel(c, 24, False, None)
        o += panel(c, 452, True, best)
        o.append(f'<text x="24" y="{H - 14}" font-size="11" fill="{c["faint"]}">Memory: measured on an RTX 4050 '
                 'Laptop (6 GB), random weights of the stated shape. Shared-prompt results equal separate sequences '
                 'in fp64 tests.</text>')
        o.append("</svg>\n")
        out = ROOT / f"docs/how-it-works-{name}.svg"
        out.write_text("\n".join(o), encoding="utf-8")
        print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
