"""Rebuild the article's SVG figures from the aggregate comparisons."""

import json
from html import escape
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "scores.json").read_text())["recorded_subset"]
RUN = json.loads((HERE / "streams.json").read_text())
NAMES = {
    "stemgenrt": "StemGenRT 0.7",
    "small": "Small",
    "medium": "Medium",
    "quality": "Quality",
    "deformer_s": "DeFormer-S",
    "deformer_m": "DeFormer-M",
}
BLUE, MINT, GOLD = "#75afff", "#5adebe", "#ffc382"
INK, SOFT, GRID = "#f4f5fa", "#b9c6da", "#344152"
WIDTH = 840


class Figure:
    def __init__(self, height, title, sub):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(sub)}</desc>',
            f'<rect width="{WIDTH}" height="{height}" rx="16" fill="#131b28"/>',
            '<g font-family="Inter, DejaVu Sans, sans-serif">',
        ]
        self.text(26, 38, title, size=23, bold=True)
        self.text(26, 66, sub, SOFT, 16)

    def text(self, x, y, label, color=INK, size=17, anchor="start", bold=False):
        self.svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
            f"{escape(str(label))}</text>"
        )

    def bar(self, x, y, width, color, h=12):
        self.svg.append(
            f'<rect x="{x:.2f}" y="{y - h / 2:.2f}" width="{width:.2f}" '
            f'height="{h}" rx="{min(4, h / 2)}" fill="{color}"/>'
        )

    def line(self, x, top, bottom, color=GRID):
        self.svg.append(f'<path d="M{x:.2f} {top}V{bottom}" stroke="{color}"/>')

    def save(self, name):
        (HERE / (name + ".svg")).write_text("\n".join(self.svg + ["</g></svg>", ""]))


def separation():
    f = Figure(
        422,
        "Separation on the same 18 recordings",
        "Stereo SDR in dB  /  Higher is better  /  Both columns use the same scale",
    )
    for x, key, label, color in [
        (198, "four", "Four stems", BLUE),
        (522, "six", "Six stems", MINT),
    ]:
        f.text(x, 111, label, color, bold=True)
        for n in (0, 5, 10, 15):
            pos = x + 14 * n
            f.line(pos, 123, 381)
            f.text(pos, 403, n, SOFT, 15, "middle")
        for i, (model, name) in enumerate(NAMES.items()):
            y = 144 + i * 39 + (21 if i >= 4 else 0)
            if key == "four":
                f.text(26, y + 5, name)
            value = DATA["scores"][model].get(key)
            if value is None:
                f.text(x + 9, y + 5, "Four outputs only", SOFT, 15)
                continue
            f.bar(x, y, 14 * value, color)
            f.text(x + 288, y + 5, f"{value:.3f}", anchor="end")
    f.bar(26, 291, 788, GRID, 1)
    f.save("separation")


def baseline():
    f = Figure(
        322,
        "Where Small gained and lost ground",
        "Change in median SDR vs StemGenRT 0.7  /  Four stems, 18 recordings",
    )
    zero, scale = 367, 140
    for n in range(-1, 3):
        x = zero + n * scale
        f.line(x, 118, 274, SOFT if n == 0 else GRID)
        f.text(x, 103, f"{n:+} dB" if n else "0", SOFT, 15, "middle")
    for i, (key, label) in enumerate(
        zip(
            ("drums", "bass", "vocals", "fold"),
            ("Drums", "Bass", "Vocals", "Other (folded)"),
        )
    ):
        val = (
            DATA["scores"]["small"]["medians"][key]
            - DATA["scores"]["stemgenrt"]["medians"][key]
        )
        y = 137 + i * 40
        color = MINT if val > 0 else GOLD
        f.text(26, y + 5, label)
        f.bar(min(zero, zero + val * scale), y, abs(val) * scale, color, 14)
        f.text(809, y + 6, f"{val:+.3f}", color, anchor="end", bold=True)
    f.text(zero - 12, 301, "StemGenRT ahead", GOLD, 15, "end")
    f.text(zero + 12, 301, "Small ahead", MINT, 15)
    f.save("baseline")


def timing():
    f = Figure(
        350,
        "Processing speed and model delay",
        "EPYC 7402P  /  Four concurrent streams  /  Four outputs each  /  44.1 kHz",
    )
    f.text(196, 109, "Speed vs real time", BLUE, bold=True)
    f.text(530, 109, "Model delay", MINT, bold=True)
    f.line(241, 126, 280, SOFT)
    f.text(241, 300, "1×", SOFT, 15, "middle")
    for i, (name, entry) in enumerate(RUN["models"].items()):
        y = 143 + i * 40
        speed = (
            RUN["count"]
            * RUN["hop"]
            / RUN["rate"]
            / median(r["seconds"] for r in entry["runs"])
        )
        delay = 1000 * entry["measured_frames"] / RUN["rate"]
        f.text(26, y + 5, NAMES[name])
        f.bar(196, y, speed * 45, BLUE)
        f.text(486, y + 5, f"{speed:.2f}×", anchor="end")
        f.bar(530, y, delay * 7.7, MINT)
        f.text(814, y + 5, f"{delay:.2f} ms", anchor="end")
    f.text(
        26,
        330,
        "ONNX Runtime vs Audivane’s Rust engine via Python. Device buffering excluded.",
        SOFT,
        15,
    )
    f.save("timing")


def uncertainty():
    f = Figure(
        340,
        "How much does the recording choice matter?",
        "Four-stem SDR vs StemGenRT 0.7  /  Paired 95% intervals on 18 recordings",
    )

    def pos(delta):
        return 270 + delta * 162

    for tick in (-0.5, 0, 0.5, 1, 1.5, 2, 2.5):
        f.line(pos(tick), 125, 272, SOFT if tick == 0 else GRID)
        f.text(pos(tick), 110, f"{tick:g}", SOFT, 15, "middle")
    for i, key in enumerate(("small", "medium", "quality")):
        y = 150 + 49 * i
        a, b = DATA["paired"][key + " minus stemgenrt"]["percentile95"]
        delta = DATA["scores"][key]["four"] - DATA["scores"]["stemgenrt"]["four"]
        f.text(26, y + 6, NAMES[key])
        f.bar(pos(a), y, pos(b) - pos(a), BLUE, 3)
        for t in (a, b):
            f.line(pos(t), y - 8, y + 8, BLUE)
        f.svg.append(f'<circle cx="{pos(delta):.2f}" cy="{y}" r="7" fill="{BLUE}"/>')
        f.text(814, y + 6, f"{delta:+.3f} dB", anchor="end")
    f.text(
        26,
        309,
        "Dots show the observed difference. The vertical line at zero marks a tie.",
        SOFT,
        16,
    )
    f.save("uncertainty")


def attention():
    f = Figure(
        336,
        "How much did attention help?",
        "Loss in six-stem SDR after disabling each path in Quality  /  75 mixes",
    )
    # R48B, 25,000 updates. Full minus ablated, with paired bootstrap intervals.
    rows = [
        ("Joint attention", 0.589, 0.227, 0.746),
        ("Within-group attention", 0.582, 0.188, 0.700),
        ("Both passes", 0.872, 0.427, 1.132),
        ("Joint + ownership", 1.158, 0.685, 1.380),
    ]
    for tick in (0, 0.5, 1, 1.5):
        x = 260 + 284 * tick
        f.line(x, 119, 279)
        f.text(x, 103, f"{tick:g}", SOFT, 15, "middle")
    for i, (label, loss, a, b) in enumerate(rows):
        y = 139 + i * 41
        f.text(26, y + 5, label)
        f.bar(260 + 284 * a, y, 284 * (b - a), MINT, 3)
        for v in (a, b):
            f.line(260 + 284 * v, y - 8, y + 8, MINT)
        f.svg.append(
            f'<circle cx="{260 + 284 * loss:.2f}" cy="{y}" r="7" fill="{MINT}"/>'
        )
        f.text(814, y + 6, f"{loss:.3f} dB", anchor="end")
    f.text(
        26,
        311,
        "Points show the drop in score. Lines show paired 95% bootstrap intervals.",
        SOFT,
        16,
    )
    f.save("attention")


if __name__ == "__main__":
    attention()
    separation()
    baseline()
    timing()
    uncertainty()
