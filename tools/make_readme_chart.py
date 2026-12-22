"""Write docs/grpo-memory.svg, the animated README chart, from the measured GRPO run.

python tools/make_readme_chart.py   (reads benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl)

An SVG with SMIL animation: GitHub shows it through <img> (no scripts needed), the last frame stays, and the
colors follow the viewer's light or dark system theme.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/gpu/results/laptop-rtx4050-grpo.jsonl"
OUT = ROOT / "docs/grpo-memory.svg"
ROWS = [("torch_adamw_bf16", "AdamW (fused)"), ("adalomo_bf16", "AdaLomo"), ("lomo_bf16", "LOMO"),
        ("dsc_stream_adafactor_bf16", "DSC streamed Adafactor"), ("dsc_stream_bf16", "DSC direct-stream SGD")]
CARD = 6.0  # GB, RTX 4050 Laptop


def load():
    runs = {}
    for line in RAW.read_text().splitlines():
        r = json.loads(line)
        if r.get("size") == "0.5B" and "method" in r:
            runs[(r["layout"], r["method"])] = None if r.get("oom") else r["peak_bytes"] / 2 ** 30
    return runs


def main():
    runs = load()
    W, left, right, top, row_h = 860, 200, 30, 100, 58
    scale = (W - left - right) / 6.6
    H = top + row_h * len(ROWS) + 58
    x = lambda gb: left + gb * scale
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
           '<style>',
           '.t{fill:#1f2328}.m{fill:#59636e}.g{stroke:#d1d9e0}.sep{fill:#d1d9e0}.oom{fill:#cf222e}'
           '.dsc{fill:#1a7f37}.oth{fill:#0969da}.wall{stroke:#cf222e}',
           '@media (prefers-color-scheme: dark){.t{fill:#f0f6fc}.m{fill:#9198a1}.g{stroke:#3d444d}'
           '.sep{fill:#3d444d}.oom{fill:#ff7b72}.dsc{fill:#3fb950}.oth{fill:#4493f8}.wall{stroke:#ff7b72}}',
           '</style>',
           f'<text class="t" x="20" y="30" font-size="18" font-weight="600">One GRPO step: peak GPU memory</text>',
           f'<text class="m" x="20" y="52" font-size="13">Qwen2.5-0.5B shape \u00b7 bf16 \u00b7 prompt 2,048 '
           'tokens + 8 completions \u00d7 256 \u00b7 checkpointing \u00b7 RTX 4050 Laptop, 6 GB</text>',
           f'<rect class="sep" x="{left}" y="64" width="14" height="10" rx="2"/>'
           f'<text class="m" x="{left + 20}" y="73" font-size="12">8 separate sequences (usual trainer)</text>',
           f'<rect class="oth" x="{left + 260}" y="64" width="14" height="10" rx="2"/>'
           f'<text class="m" x="{left + 280}" y="73" font-size="12">shared prompt, DSC Core</text>']
    for gb in range(0, 7):
        out.append(f'<line class="g" x1="{x(gb):.1f}" y1="{top - 6}" x2="{x(gb):.1f}" '
                   f'y2="{top + row_h * len(ROWS)}" stroke-width="1"/>'
                   f'<text class="m" x="{x(gb):.1f}" y="{top + row_h * len(ROWS) + 18}" font-size="12" '
                   f'text-anchor="middle">{gb} GB</text>')
    out.append(f'<line class="wall" x1="{x(CARD):.1f}" y1="{top - 10}" x2="{x(CARD):.1f}" '
               f'y2="{top + row_h * len(ROWS) + 4}" stroke-width="2" stroke-dasharray="5 4"/>'
               f'<text class="oom" x="{x(CARD) - 6:.1f}" y="{top - 14}" font-size="12" text-anchor="end">'
               '6 GB card</text>')
    best = runs[("shared", "dsc_stream_bf16")]
    adamw = runs[("shared", "torch_adamw_bf16")]
    for i, (method, label) in enumerate(ROWS):
        y = top + i * row_h
        cls = "dsc" if method.startswith("dsc") else "oth"
        weight = "600" if method.startswith("dsc") else "400"
        out.append(f'<text class="t" x="{left - 12}" y="{y + 24}" font-size="14" font-weight="{weight}" '
                   f'text-anchor="end">{label}</text>')
        begin = f"{0.15 * i:.2f}s"
        sep = runs.get(("separate", method))
        sep_w = (CARD if sep is None else sep) * scale
        out.append(f'<rect class="sep" x="{left}" y="{y + 4}" height="16" rx="3" width="{sep_w:.1f}">'
                   f'<animate attributeName="width" from="0" to="{sep_w:.1f}" dur="1.2s" begin="{begin}" '
                   'fill="freeze" calcMode="spline" keySplines="0.2 0.7 0.3 1" keyTimes="0;1"/></rect>')
        if sep is None:
            out.append(f'<text class="oom" x="{left + sep_w - 6:.1f}" y="{y + 16}" font-size="12" '
                       f'font-weight="600" text-anchor="end" opacity="0">out of memory'
                       f'<animate attributeName="opacity" from="0" to="1" dur="0.3s" begin="{0.15 * i + 1.2:.2f}s"'
                       ' fill="freeze"/></text>')
        val = runs[("shared", method)]
        w = val * scale
        note = f" ({adamw / val:.1f}x less than AdamW)" if method == "dsc_stream_bf16" else ""
        out.append(f'<rect class="{cls}" x="{left}" y="{y + 24}" height="20" rx="3" width="{w:.1f}">'
                   f'<animate attributeName="width" from="0" to="{w:.1f}" dur="1.2s" begin="{0.15 * i + 0.6:.2f}s" '
                   'fill="freeze" calcMode="spline" keySplines="0.2 0.7 0.3 1" keyTimes="0;1"/></rect>'
                   f'<text class="t" x="{left + w + 8:.1f}" y="{y + 39}" font-size="13" font-weight="{weight}" '
                   f'opacity="0">{val:.2f} GB{note}<animate attributeName="opacity" from="0" to="1" dur="0.3s" '
                   f'begin="{0.15 * i + 1.8:.2f}s" fill="freeze"/></text>')
    out.append(f'<text class="m" x="20" y="{H - 12}" font-size="11">Measured run (raw data in '
               'benchmarks/gpu/results); shared-prompt gradients equal separate sequences.</text>')
    out.append('</svg>')
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}; best {best:.2f} GB")


if __name__ == "__main__":
    main()
