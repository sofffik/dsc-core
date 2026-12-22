"""Write docs/grpo-example-{light,dark}.svg: one GRPO step played stage by stage, for the README example.

python tools/make_readme_example.py   (reads benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl)

Two lanes run the same step. The usual trainer copies the 2,048-token prompt into 8 sequences and keeps every
weight gradient until one optimizer step; DSC Core runs the prompt once with the 8 completions attached and updates
each layer as soon as its gradient exists. A stage bar on top shows the stage (rollout, forward, backward, peak
memory). Memory bars share one axis, the whole 6 GB card; their end values are the measured peaks, the motion
in between is schematic. The loop starts and ends on the result, so a still frame (no SMIL) shows the outcome.
SMIL only, no scripts: GitHub plays it through <img>.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl"
CARD, T, LAYERS = 6.0, 9.0, 12  # GB card, seconds per loop, layer columns drawn
THEMES = {  # same slots as tools/make_readme_chart.py
    "light": dict(text="#1f2328", muted="#59636e", faint="#818b98", track="#eff2f5", line="#d1d9e0",
                  other="#afb8c1", accent="#257de0", oom="#d03b3b", oom_ink="#ffffff"),
    "dark": dict(text="#f0f6fc", muted="#9198a1", faint="#656c76", track="#21262d", line="#3d444d",
                 other="#4a535d", accent="#338ced", oom="#eb6263", oom_ink="#0d1117"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
W, H = 880, 458

# Loop timeline (fractions of T). The result is held across the loop boundary: frame 0 == last frame == outcome.
A, B = 0.10, 0.13   # result fades out / everything reset
C = 0.28            # rollout done (8 completions sampled)
D = 0.46            # forward sweep done
E = 0.70            # backward sweep done
F = 0.76            # usual trainer: the single optimizer step, gradients cleared
G = 0.82            # result fully shown, held to 1.0 and on to A
EPS = 0.006

# Shared memory axis (all bars, lanes and context rows)
X0, X1, XV = 540, 720, 856  # 0 GB, 6 GB, right edge of value text
UNIT = (X1 - X0) / CARD
BAR = 10


def anim(attr, pts, discrete=False):
    """pts: [(t, value)] with t in [0, 1]; adds t=0 / t=1 copies so the loop is closed."""
    pts = sorted(pts, key=lambda p: p[0])
    if pts[0][0] > 0:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < 1:
        pts.append((1.0, pts[-1][1]))
    assert pts[0][1] == pts[-1][1], (attr, pts)  # seamless loop
    times = ";".join(f"{t:.4f}" for t, _ in pts)
    vals = ";".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for _, v in pts)
    mode = ' calcMode="discrete"' if discrete else ""
    return (f'<animate attributeName="{attr}" values="{vals}" keyTimes="{times}" dur="{T:g}s"{mode} '
            'repeatCount="indefinite"/>')


def shown(on, off=None, fade=0.012):
    """Opacity points: visible on [on, off]; off=None means visible through the result hold (0..A and on..1)."""
    if off is None:
        return [(0, 1), (A, 1), (B, 0), (on, 0), (on + fade, 1), (1, 1)]
    return [(0, 0), (on, 0), (on + fade, 1), (off, 1), (off + fade, 0), (1, 0)]


def load():
    runs, weights = {}, {}
    for line in RAW.read_text().splitlines():
        r = json.loads(line)
        if r.get("size") == "0.5B" and "method" in r:
            runs[(r["layout"], r["method"])] = None if r.get("oom") else r["peak_bytes"] / 2 ** 30
            weights[(r["layout"], r["method"])] = r["weights_bytes"] / 2 ** 30
    sep = [m for (lay, m) in runs if lay == "separate"]
    assert sep and all(runs[("separate", m)] is None for m in sep), "separate rows must all be OOM"
    return runs, weights


def stage_bar(c):
    o = []
    names = [("1", "Rollout", "8 \u00d7 256 tokens"), ("2", "Forward", "all layers"),
             ("3", "Backward", "gradients and updates"), ("4", "Peak memory", "6 GB card")]
    spans = [(B, C), (C, D), (D, F), (F, 1.0)]
    gap, x, y = 12, 24, 92
    w = (W - 48 - gap * 3) / 4
    for k, ((num, name, note), (t0, t1)) in enumerate(zip(names, spans)):
        sx = x + k * (w + gap)
        base = (f'<tspan font-weight="600">{num}</tspan><tspan dx="7" font-weight="600">{name}</tspan>'
                f'<tspan dx="7">{note}</tspan>')
        o.append(f'<text x="{sx:.1f}" y="{y - 10}" font-size="12" fill="{c["faint"]}">{base}</text>')
        last = k == 3
        op = shown(t0) if last else shown(t0, t1 - EPS)
        o.append(f'<text x="{sx:.1f}" y="{y - 10}" font-size="12" fill="{c["text"]}" opacity="{op[0][1]}">'
                 f'<tspan font-weight="600">{num}</tspan>'
                 f'<tspan dx="7" font-weight="600">{name}</tspan>'
                 f'<tspan dx="7" fill="{c["muted"]}">{note}</tspan>{anim("opacity", op)}</text>')
        o.append(f'<rect x="{sx:.1f}" y="{y - 1.5}" width="{w:.1f}" height="3" rx="1.5" fill="{c["track"]}"/>')
        fill = [(0, w), (A, w), (B, 0), (t0, 0), (t1, w), (1, w)] if not last else \
               [(0, w), (A, w), (B, 0), (t0, 0), (G, w), (1, w)]
        fill = [(t, round(v, 1)) for t, v in fill]
        o.append(f'<rect x="{sx:.1f}" y="{y - 1.5}" width="{fill[0][1]}" height="3" rx="1.5" fill="{c["faint"]}">'
                 f'{anim("width", fill)}</rect>')
    return o


def meter_track(o, c, y):
    o.append(f'<rect x="{X0}" y="{y - BAR / 2}" width="{X1 - X0}" height="{BAR}" rx="{BAR / 2}" '
             f'fill="{c["track"]}"/>')


def lane(c, ty, ours, peak, wgt):
    o = []
    add = o.append
    main = c["accent"] if ours else c["other"]
    add(f'<line x1="24" y1="{ty}" x2="{W - 24}" y2="{ty}" stroke="{c["line"]}" stroke-width="1"/>')
    if ours:
        head = ("DSC CORE", "prompt once + 8 completions \u00b7 4,096 positions \u00b7 direct-stream update")
    else:
        head = ("USUAL TRAINER", "prompt copied 8\u00d7 \u00b7 18,432 positions \u00b7 AdamW")
    add(f'<text x="24" y="{ty + 24}" font-size="11.5" font-weight="600" letter-spacing="0.06em" '
        f'fill="{c["text"] if ours else c["muted"]}">{head[0]}<tspan font-weight="400" letter-spacing="0" '
        f'font-size="12" fill="{c["faint"]}" dx="10">{head[1]}</tspan></text>')

    # inputs: prompt 96 px = 2,048 tokens, completion 12 px = 256 tokens; completions are sampled in the rollout
    pitch, h = 7, 5
    rows = [ty + 40 + pitch * i for i in range(8)]
    grow = [(0, 12), (A, 12), (B, 0), (B + 0.02, 0), (C - 0.02, 12), (1, 12)]
    if ours:
        mid = (rows[0] + rows[-1]) / 2
        add(f'<rect x="24" y="{mid}" width="96" height="{h}" rx="1.5" fill="{main}" opacity="0.4"/>')
        for y in rows:
            add(f'<path d="M120 {mid + h / 2} C128 {mid + h / 2} 126 {y + h / 2} 134 {y + h / 2}" fill="none" '
                f'stroke="{c["line"]}" stroke-width="1"/>')
        cx = 136
    else:
        for y in rows:
            add(f'<rect x="24" y="{y}" width="96" height="{h}" rx="1.5" fill="{main}" opacity="0.45"/>')
        cx = 122
    for y in rows:
        add(f'<rect x="{cx}" y="{y}" width="12" height="{h}" rx="1.5" fill="{main}">{anim("width", grow)}</rect>')
    span = "1 prompt, 8 completions" if ours else "8 prompts, 8 completions"
    add(f'<text x="24" y="{ty + 108}" font-size="11.5" fill="{c["muted"]}">{span}</text>')

    # layers: weights on top, gradient slot below. Forward sweeps left to right, backward right to left.
    lx, pw, cw, wy, gy, rh = 232, 22, 14, ty + 38, ty + 64, 20
    add(f'<text x="{lx - 8}" y="{wy + 14}" font-size="10.5" fill="{c["faint"]}" text-anchor="end">weights</text>')
    add(f'<text x="{lx - 8}" y="{gy + 14}" font-size="10.5" fill="{c["faint"]}" text-anchor="end">grads</text>')
    step = (D - C) / LAYERS
    bstep = (E - D) / LAYERS
    for k in range(LAYERS):
        x = lx + pw * k
        add(f'<rect x="{x}" y="{wy}" width="{cw}" height="{rh}" rx="2" fill="{c["track"]}"/>')
        add(f'<rect x="{x + 0.5}" y="{gy + 0.5}" width="{cw - 1}" height="{rh - 1}" rx="2" fill="none" '
            f'stroke="{c["line"]}" stroke-dasharray="2 2"/>')
        tf = C + step * k                     # forward reaches layer k
        tb = D + bstep * (LAYERS - 1 - k)     # backward reaches layer k
        add(f'<rect x="{x + 0.75}" y="{wy + 0.75}" width="{cw - 1.5}" height="{rh - 1.5}" rx="2" fill="none" '
            f'stroke="{c["muted"]}" stroke-width="1.5" opacity="0">'
            f'{anim("opacity", [(0, 0), (tf, 0), (tf + 0.008, 1), (tf + 0.045, 0)])}</rect>')
        wpts = [(0, 0)]
        if ours:  # gradient exists for a moment, the layer is updated in place, the gradient is gone
            gpts = [(0, 0), (tb, 0), (tb + 0.006, 1), (tb + 0.022, 1), (tb + 0.036, 0)]
            wpts += [(tb + 0.018, 0), (tb + 0.026, 1), (tb + 0.06, 0)]
        else:     # gradients pile up until the one optimizer step, then zero_grad
            gpts = [(0, 0), (tb, 0), (tb + 0.006, 1), (E + 0.006, 1), (F, 0)]
            wpts += [(E, 0), (E + 0.008, 1), (F + 0.02, 0)]
        add(f'<rect x="{x}" y="{gy}" width="{cw}" height="{rh}" rx="2" fill="{main}" opacity="0">'
            f'{anim("opacity", gpts)}</rect>')
        add(f'<rect x="{x}" y="{wy}" width="{cw}" height="{rh}" rx="2" fill="{main}" opacity="0">'
            f'{anim("opacity", wpts)}</rect>')
    if ours:
        add(f'<text x="{lx}" y="{ty + 108}" font-size="11.5" fill="{c["muted"]}">'
            'each layer updated the moment its gradient exists</text>')
    else:  # the caption names the optimizer step while it happens
        win = [(0, 0), (E - 0.004, 0), (E + 0.006, 1), (F + 0.05, 1), (F + 0.06, 0)]
        add(f'<text x="{lx}" y="{ty + 108}" font-size="11.5" fill="{c["muted"]}">every gradient kept until one '
            f'optimizer step{anim("opacity", [(t, 1 - v) for t, v in win])}</text>')
        add(f'<text x="{lx}" y="{ty + 108}" font-size="11.5" font-weight="600" fill="{c["text"]}" opacity="0">'
            f'optimizer step: all layers at once, then grads freed{anim("opacity", win)}</text>')

    # memory: starts at the resident weights, rises through the step, ends at the measured peak
    my = ty + 58
    add(f'<text x="{X0}" y="{my - 14}" font-size="11" fill="{c["faint"]}">GPU memory</text>')
    add(f'<text x="{X1}" y="{my - 14}" font-size="11" fill="{c["faint"]}" text-anchor="end">6 GB card</text>')
    meter_track(o, c, my)
    full = X1 - X0
    end = full * min(peak, CARD) / CARD if peak else full
    base = wgt * UNIT
    mid = base + (0.6 if ours else 0.88) * (end - base)
    pts = [(0, end), (A, end), (B, base), (C, base), (D, mid), (E, end), (1, end)]
    pts = [(t, round(v, 1)) for t, v in pts]
    add(f'<rect x="{X0}" y="{my - BAR / 2}" width="{pts[0][1]}" height="{BAR}" rx="{BAR / 2}" fill="{main}">'
        f'{anim("width", pts)}</rect>')
    op = shown(F)
    if peak:
        add(f'<g opacity="1">{anim("opacity", op)}'
            f'<text x="{XV}" y="{my + 5}" font-size="15" font-weight="600" text-anchor="end" '
            f'font-variant-numeric="tabular-nums" fill="{c["text"]}">{peak:.2f} GB</text>'
            f'<text x="{XV}" y="{my + 22}" font-size="11" text-anchor="end" fill="{c["faint"]}">'
            'peak \u00b7 direct-stream SGD</text></g>')
    else:
        add(f'<g opacity="1">{anim("opacity", op)}'
            f'<rect x="{X0}" y="{my - BAR / 2}" width="{full}" height="{BAR}" rx="{BAR / 2}" fill="{c["oom"]}"/>'
            f'<circle cx="{XV - 112}" cy="{my}" r="6.5" fill="{c["oom"]}"/>'
            f'<path d="M{XV - 114.3} {my - 2.3}l4.6 4.6m0 -4.6l-4.6 4.6" stroke="{c["oom_ink"]}" '
            'stroke-width="1.5" stroke-linecap="round"/>'
            f'<text x="{XV}" y="{my + 5}" font-size="14" font-weight="600" text-anchor="end" fill="{c["text"]}">'
            'out of memory</text>'
            f'<text x="{XV}" y="{my + 22}" font-size="11" text-anchor="end" fill="{c["faint"]}">'
            'with every optimizer tested</text></g>')
    return o


def context(c, ty, runs):
    o = []
    add = o.append
    add(f'<line x1="24" y1="{ty}" x2="{W - 24}" y2="{ty}" stroke="{c["line"]}" stroke-width="1"/>')
    add(f'<text x="24" y="{ty + 24}" font-size="11.5" font-weight="600" letter-spacing="0.06em" '
        f'fill="{c["muted"]}">SAME SHARED PROMPT, OTHER OPTIMIZERS</text>')
    add(f'<text x="24" y="{ty + 42}" font-size="12" fill="{c["faint"]}">4,096 positions; only the update differs '
        'from DSC Core above</text>')
    for i, (method, label) in enumerate((("torch_adamw_bf16", "AdamW"), ("adalomo_bf16", "AdaLomo"),
                                         ("lomo_bf16", "LOMO"))):
        y = ty + 20 + 20 * i
        gb = runs[("shared", method)]
        add(f'<text x="{X0 - 12}" y="{y + 4.5}" font-size="12.5" text-anchor="end" fill="{c["text"]}">{label}</text>')
        meter_track(o, c, y)
        w = round(gb * UNIT, 1)
        t0 = F + 0.015 * i
        pts = [(0, w), (A, w), (B, 0), (t0, 0), (t0 + 0.05, w), (1, w)]
        add(f'<rect x="{X0}" y="{y - BAR / 2}" width="{w}" height="{BAR}" rx="{BAR / 2}" fill="{c["other"]}">'
            f'{anim("width", pts)}</rect>')
        add(f'<text x="{XV}" y="{y + 4.5}" font-size="12.5" text-anchor="end" font-variant-numeric="tabular-nums" '
            f'fill="{c["text"]}">{gb:.2f} GB{anim("opacity", shown(t0 + 0.04))}</text>')
    return o


def svg(runs, weights, c):
    best = runs[("shared", "dsc_stream_bf16")]
    others = {m: runs[("shared", m)] for m in ("torch_adamw_bf16", "adalomo_bf16", "lomo_bf16")}
    label = ("One GRPO step played in four stages: rollout, forward, backward, peak memory. Qwen2.5-0.5B shape, "
             "bf16, prompt 2,048 tokens plus 8 completions of 256. Usual trainer: the prompt is copied into 8 "
             "sequences (18,432 positions) and every weight gradient is kept until one AdamW step; out of memory "
             "on a 6 GB RTX 4050 Laptop with every optimizer tested. DSC Core: the prompt runs once with the 8 "
             "completions attached (4,096 positions) and each layer is updated as soon as its gradient exists; "
             f"{best:.2f} GB. Same shared prompt with other optimizers: AdamW {others['torch_adamw_bf16']:.2f} GB, "
             f"AdaLomo {others['adalomo_bf16']:.2f} GB, LOMO {others['lomo_bf16']:.2f} GB.")
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-label="{label}">',
         f'<text x="24" y="36" font-size="20" font-weight="600" fill="{c["text"]}">One GRPO step, stage by stage</text>',
         f'<text x="24" y="58" font-size="13" fill="{c["muted"]}">Prompt 2,048 tokens + 8 completions \u00d7 256 '
         '\u00b7 Qwen2.5-0.5B shape, bf16, gradient checkpointing \u00b7 same log-probs and gradients in both lanes'
         '</text>']
    o += stage_bar(c)
    o += lane(c, 106, False, runs[("separate", "torch_adamw_bf16")], weights[("separate", "torch_adamw_bf16")])
    o += lane(c, 226, True, best, weights[("shared", "dsc_stream_bf16")])
    o += context(c, 346, runs)
    o.append(f'<text x="24" y="{H - 28}" font-size="11" fill="{c["faint"]}">Measured on an RTX 4050 Laptop (6 GB), '
             'random weights of the stated shape; shared-prompt results equal separate sequences in fp64 tests.'
             f'<tspan x="24" dy="15">Memory bars move schematically during the step; their end values are the '
             'measured peaks. 12 of the 24 layers drawn.</tspan></text>')
    o.append("</svg>\n")
    return "\n".join(o)


def main():
    runs, weights = load()
    for name, colors in THEMES.items():
        out = ROOT / f"docs/grpo-example-{name}.svg"
        out.write_text(svg(runs, weights, colors), encoding="utf-8")
        print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
