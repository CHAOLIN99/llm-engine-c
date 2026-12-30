"""Prints the tables of the final comparison as Markdown and draws its chart, so that no number is copied by hand.

Usage: python3 tools/report.py cold.json hot.json chart.svg   # both files come from tools/compare.py
"""

import json
import sys
from pathlib import Path
from statistics import median

from compare import speeds

OURS = {
    "1. Plain loops, 1 thread": "ours, plain bin, 1 threads",
    "2. Accelerate, 1 thread": "ours, accelerate bin, 1 threads",
    "3. Accelerate, 3 threads": "ours, accelerate bin, 3 threads",
    "4. 8-bit, 3 threads": "ours, neon q8, 3 threads",
    "5. 4-bit, 3 threads": "ours, neon q4, 3 threads",
}
COLORS = {"this engine": "#257de0", "llama.cpp": "#f47230", "llama2.c": "#00b894"}
LEFT, WIDTH, ROW, PANEL = 210, 760, 26, 290


def cell(settings, name):
    if name not in settings:
        return "–"
    values = speeds(settings[name]["runs"])
    digits = 0 if median(values) >= 100 else 1
    return f"{median(values):,.{digits}f} ({min(values):,.{digits}f}-{max(values):,.{digits}f})"


def middle(settings, name):
    return median(speeds(settings[name]["runs"]))


def best(settings, bits):
    """The fastest of llama.cpp's thread counts."""
    names = [name for name in settings if name.startswith(f"llama.cpp, {bits}") and name.endswith("threads")]
    return max(names, key=lambda name: middle(settings, name))


def tables(cold, hot):
    print("| | " + " | ".join(f"{Path(m).name}, cold | {Path(m).name}, hot" for m in cold) + " |")
    print("|---" * (1 + 2 * len(cold)) + "|")
    for label, name in OURS.items():
        print(f"| {label} | " + " | ".join(f"{cell(cold[m], name)} | {cell(hot[m], name)}" for m in cold) + " |")
    print("\n| | " + " | ".join(Path(m).name for m in cold) + " |")
    print("|---" * (1 + len(cold)) + "|")
    others = {name for settings in cold.values() for name in settings if not name.startswith("ours")}
    for name in sorted(others):
        print(f"| {name.replace(' 1 threads', ' 1 thread')} | " + " | ".join(cell(cold[m], name) for m in cold) + " |")


def chart(cold):
    parts = []

    def text(x, y, words, style=""):
        parts.append(f'<text x="{x:.0f}" y="{y}" {style}>{words}</text>')

    text(16, 28, "Tokens per second when generating, cold, on the CPU", 'font-size="16" font-weight="600"')
    for i, (engine, color) in enumerate(COLORS.items()):
        parts.append(f'<rect x="{16 + 110 * i}" y="42" width="12" height="12" rx="2" fill="{color}"/>')
        text(34 + 110 * i, 52, engine, 'fill="#666666"')
    for i, (model, settings) in enumerate(cold.items()):
        rows = [(label, middle(settings, name), "this engine") for label, name in OURS.items()]
        rows.append(("llama2.c, 32-bit, 1 thread", middle(settings, "llama2.c, Ofast"), "llama2.c"))
        for bits in ("32-bit", "8-bit", "4-bit"):
            rows.append((best(settings, bits), middle(settings, best(settings, bits)), "llama.cpp"))
        top = 88 + PANEL * i
        text(16, top, Path(model).name, 'font-weight="600"')
        scale = (WIDTH - LEFT - 70) / max(value for _, value, _ in rows)
        for j, (label, value, engine) in enumerate(rows):
            y, end = top + 14 + ROW * j, LEFT + value * scale
            text(LEFT - 10, y + 13, label, 'text-anchor="end"')
            parts.append(f'<path d="M{LEFT} {y}H{end - 4:.1f}q4 0 4 4v10q0 4 -4 4H{LEFT}z" fill="{COLORS[engine]}"/>')
            text(end + 6, y + 13, f"{value:,.0f}")
        parts.append(f'<path d="M{LEFT} {top + 8}v{ROW * len(rows) + 4}" stroke="#c2c2c2"/>')
    height = 88 + PANEL * len(cold) - 24
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" font-size="13" fill="#191919" '
            f'font-family="-apple-system, Helvetica, Arial, sans-serif">'
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            + "\n".join(parts) + "</svg>\n")  # fmt: skip


def main():
    cold, hot = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
    models = [word for word in cold["command"] if word in cold["results"]]  # the results are in random order
    cold, hot = ({model: file["results"][model] for model in models} for file in (cold, hot))
    tables(cold, hot)
    Path(sys.argv[3]).write_text(chart(cold))


if __name__ == "__main__":
    main()
