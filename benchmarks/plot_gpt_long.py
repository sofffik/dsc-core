"""Render the verified 100-step report as a standalone SVG with just Python."""
import json
import math
from pathlib import Path

from check_gpt_long import summarize


def chart(report):
    stats = summarize(report)["runs"]
    ink, muted, teal, orange = "#142c42", "#4c6478", "#007968", "#b84716"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 438" role="img">',
           '<title>GPT-2 small on 800 unique inputs, four CPU threads</title>',
           '<desc>Training throughput by method and validation loss by step. '
           'The table below provides final numbers for each run.</desc>',
           '<rect width="1080" height="438" fill="#f7fafb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=15, color=ink, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')

    label(32, 40, "GPT-2 small    /    100 updates on 800 unique inputs", 24, bold=True)
    label(32, 72, "Four CPU threads   ·   12,800 training targets per method   ·   One run per method", 16, muted)
    label(32, 123, "Training throughput", 20, bold=True)
    label(32, 149, "Target tokens per second  ·  Higher is faster", 15, muted)
    label(558, 123, "Validation loss", 20, bold=True)
    label(558, 149, "Nats per token  ·  Lower is better", 15, muted)
    top = max(s["tokens_per_s"] for s in stats.values())
    for i, (key, name, color) in enumerate([
        ("torch", "PyTorch SGD", muted), ("in-backward", "In-backward", muted),
        ("auto", "Auto SGD", teal), ("adamw", "AdamW", orange)
    ]):
        y = 195 + i * 46
        value = stats[key]["tokens_per_s"]
        width = round(264 * value / top)
        label(32, y + 5, name, bold=True)
        svg.append(f'<rect x="162" y="{y-11}" width="{width}" height="22" rx="3" fill="{color}"/>')
        label(173 + width, y + 5, f"{value:.1f}", 16, color, True)

    # The SGD variants are checked for agreement by summarize().
    series = {}
    for key in ("auto", "adamw"):
        run = report["runs"][key]
        series[key] = [run["initial_nll"], *(p["validation_nll"] for p in run["points"])]
    low = math.floor(min(map(min, series.values())) * 5) / 5
    high = math.ceil(max(map(max, series.values())) * 5) / 5
    span = max(0.4, high - low)
    for i in range(5):
        y = 176 + 40 * i
        label(598, y + 5, f"{low + (4-i)*span/4:.2f}", 14, muted, anchor="end")
        svg.append(f'<path d="M610 {y}H1030" stroke="#cfdae2"/>')
    for i in range(0, 11, 2):
        label(610 + 42 * i, 361, str(10 * i), 14, muted, anchor="middle")
    label(820, 383, "Training step", 14, muted, anchor="middle")
    for key, color in (("auto", teal), ("adamw", orange)):
        points = [(610 + i * 42, round(336 - 160 * (v-low) / span, 1))
                  for i, v in enumerate(series[key])]
        data = " ".join(f"{x},{y}" for x, y in points)
        svg.append(f'<polyline points="{data}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in points:
            svg.append(f'<circle cx="{x}" cy="{y}" r="3.6" fill="{color}"/>')
    label(32, 412, "Validation used 512 held-out targets every 10 steps.", 15, muted)
    label(610, 412, "Auto SGD", 15, teal, True)
    label(728, 412, "AdamW", 15, orange, True)
    return "\n".join([*svg, "</g>", "</svg>"])


if __name__ == "__main__":
    path = Path(__file__).with_name("gpt-long-cpu.json")
    print(chart(json.loads(path.read_text(encoding="utf-8"))))
