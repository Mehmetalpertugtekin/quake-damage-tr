"""Figure 11: the method as one flowchart (data -> registration -> model -> building verdict).

Drawn with matplotlib so it matches the other report figures; every number is a fixed setting of the
method (configs/default.yaml, src/quakedmg/registration.py, notebooks 02-04).
    python scripts/make_pipeline_figure.py         -> results/figures/fig11_pipeline.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

INK, INK2, RULE, PANEL = "#191919", "#5d6b78", "#c9d1d9", "#f4f6f8"
BLUE, ORANGE = "#257de0", "#f47230"
W, H = 100, 50

fig = plt.figure(figsize=(10.4, 5.2), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(2.2, H - 1.2); ax.axis("off")


def panel(x, title, w=23.2):
    ax.add_patch(FancyBboxPatch((x, 7.2), w, 40.6, boxstyle="round,pad=0,rounding_size=0.8", fc=PANEL, ec=RULE, lw=0.8))
    ax.text(x + 1.2, 46.2, title, fontsize=9, fontweight="bold", color=INK, va="center")


def box(x, y, w, h, text, ec=INK2, fc="white", size=7.3, bold_first=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec=ec, lw=0.9))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h / 2 + (len(lines) - 1) * 0.95, lines[0], ha="center", va="center", fontsize=size,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2 - 0.95, "\n".join(lines[1:]), ha="center", va="center", fontsize=size - 0.4,
                color=INK, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.25)
    return (x, y, w, h)


def arrow(p, q, label=None, style="-|>", ls="-", color=INK2, rad=0.0, lpos=0.5, loff=(0, 0)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, lw=0.9, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if label:
        ax.text(p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1], label, fontsize=6.8,
                color=INK2, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.6))


def route(points, label=None, lxy=None, rot=0):
    """Orthogonal connector through the gaps between panels; arrowhead on the last segment."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=INK2, lw=0.9, solid_capstyle="butt")
    arrow(points[-2], points[-1])
    if label:
        ax.text(*lxy, label, fontsize=6.8, color=INK2, ha="center", va="center", rotation=rot,
                bbox=dict(fc="white", ec="none", pad=0.6))


top = lambda b: (b[0] + b[2] / 2, b[1] + b[3])
bot = lambda b: (b[0] + b[2] / 2, b[1])
right = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
left = lambda b: (b[0], b[1] + b[3] / 2)

# 1 data
panel(1.0, "1  Data for Türkiye")
a = box(2.2, 36.5, 20.8, 7.6, "BRIGHT tile\npre-event image + building labels\n1024 × 1024 px, 0.30–0.35 m", bold_first=True)
b = box(2.2, 25.5, 20.8, 7.6, "Maxar post-event scenes\n10 scenes, taken within\n10 days of the earthquake", bold_first=True)
c = box(2.2, 13.0, 20.8, 8.4, "Scene that covers the tile,\nresampled onto the\ntile's pixel grid")
arrow(bot(a), (bot(a)[0], top(b)[1]))
arrow(bot(b), top(c))

# 2 registration
panel(25.6, "2  Registration (post onto pre)")
d = box(26.8, 38.0, 20.8, 6.0, "Gradient magnitude of both\nimages (Gaussian σ = 1)")
e = box(26.8, 29.5, 20.8, 6.6, "NCC search ±30 px at half res.,\nthen ±2 px at full res.\n+ parabola fit")
cx, cy = 37.2, 22.4
ax.add_patch(Polygon([(cx, cy + 3.9), (cx + 9.6, cy), (cx, cy - 3.9), (cx - 9.6, cy)], fc="white", ec=INK2, lw=0.9))
ax.text(cx, cy, "Peak reliable?\nambiguity ≤ 0.03, NCC ≥ 0.05", ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.2)
g = box(26.8, 9.0, 8.6, 6.4, "Tile's own\nshift")
h = box(36.6, 9.0, 11.0, 6.4, "Median of ≥ 2\nreliable tiles,\n≤ 600 m, else 1,200 m", size=6.8)
arrow(bot(d), top(e))
arrow(bot(e), (cx, cy + 3.9))
arrow((cx - 6.5, cy - 1.3), top(g), "yes", lpos=0.45)
arrow((cx + 6.5, cy - 1.3), top(h), "no", lpos=0.45)
route([(23.0, 17.2), (24.9, 17.2), (24.9, 41.0), (26.8, 41.0)])

# 3 model
panel(50.2, "3  Siamese U-Net")
i = box(51.4, 38.6, 20.8, 5.6, "xBD train + tier3\n6,177 image pairs")
j = box(51.4, 28.0, 20.8, 7.8, "Shared ResNet-34 encoder\nfor pre and post, 1×1 fusion\nper level, U-Net decoder", fc="#eaf2fc", ec=BLUE)
k = box(51.4, 19.0, 9.8, 6.4, "D1 model\nzero-shot\n= D2", size=6.9)
l = box(62.4, 19.0, 9.8, 6.4, "D3: fine-tune\nk = 10/50/200\npool tiles", size=6.9)
arrow(bot(i), top(j), "train (D1)", lpos=0.5, loff=(4.2, 0))
arrow((56.3, 28.0), top(k)); arrow(right(k), left(l))
# aligned pair from registration into the network
ax.plot([31.1, 31.1, 48.9], [9.0, 8.1, 8.1], color=INK2, lw=0.9)
ax.plot([42.1, 42.1], [9.0, 8.1], color=INK2, lw=0.9)
route([(48.9, 8.1), (48.9, 31.9), (51.4, 31.9)], "aligned pre/post pair", (48.9, 20.0), rot=90)
ax.add_patch(FancyBboxPatch((51.4, 9.0), 20.8, 6.4, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=RULE, lw=0.8, ls="--"))
ax.text(61.8, 12.2, "Split: 0.05° blocks, seed 42\npool half → fine-tuning\ntest half → evaluation only", ha="center",
        va="center", fontsize=6.6, color=INK2, linespacing=1.2)
arrow((67.3, 15.4), bot(l), ls=(0, (2, 2)))

# 4 verdict and evaluation
panel(74.8, "4  Building verdict and evaluation")
m = box(76.0, 37.0, 20.8, 7.0, "Per-pixel probabilities\nbackground · intact ·\ndamaged · destroyed")
n = box(76.0, 24.4, 20.8, 9.4, "In each reference footprint\nthe pixels vote over the\n3 damage classes;\ntie → higher mean probability")
o = box(76.0, 9.0, 20.8, 12.0, "Test half\n580 tiles, 38,951 buildings\nF1, destroyed recall/precision,\nfalse-alarm rate,\npaired bootstrap over tiles", bold_first=True)
route([(72.2, 31.9), (73.5, 31.9), (73.5, 40.5), (76.0, 40.5)])
arrow(bot(m), top(n)); arrow(bot(n), top(o))

ax.text(1.0, 3.6, "Test-half tiles: 431 use their own shift, 101 the 600 m median, 48 the 1,200 m median. "
        "All thresholds are fixed settings of the method, not tuned on the test half.", fontsize=6.8, color=INK2)

out = Path("results/figures/fig11_pipeline.png"); out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight", facecolor="white"); print("wrote", out)
