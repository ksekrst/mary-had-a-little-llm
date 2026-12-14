"""Slide 2 figure: 90, 150 and 210 degree bands withheld, layer 0, 140 chromatic colors.

Numbers copied from the mary_plus run logs.
"""
from decimal import Decimal, ROUND_HALF_UP

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def r1(v):
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# order: (90: BLIP-2, Qwen), (150: BLIP-2, Qwen), (210: BLIP-2, Qwen)
WORD = {"pred": [34, 39, 12, 16, 4, 24], "copy": [41, 33, 29, 25, 18, 18]}
SHADE = {"pred": [55.43, 38.70, 89.83, 76.44, 98.17, 79.13],
         "copy": [34.91, 34.91, 47.19, 47.19, 51.90, 51.90]}
XPOS = [0, 1.35, 3.2, 4.55, 6.4, 7.75]
MODELS = ["BLIP-2", "Qwen"] * 3
GROUPS = [(0.675, "90° band withheld"), (3.875, "150° band withheld"), (7.075, "210° band withheld")]
W = 0.56
GAP = 0.05

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16})
fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.9))

panels = [
    (axes[0], WORD, "Right color word (%)", "higher is better",
     lambda v: f"{v:.0f}", (0, 104), [0, 25, 50, 75, 100],
     ["0%", "25%", "50%", "75%", "100%"]),
    (axes[1], SHADE, "Shade error (ΔE)", "lower is better",
     lambda v: str(Decimal(str(v)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)), (0, 108), [0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"]),
]

for ax, d, title, sub, fmt, ylim, yt, ytl in panels:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors=INK2)
    for key, col, side in (("pred", BLUE, -1), ("copy", ORANGE, 1)):
        xs = [x + side * (W + GAP) / 2 for x in XPOS]
        ax.bar(xs, d[key], width=W, color=col, linewidth=0, zorder=3)
        for x, v in zip(xs, d[key]):
            ax.annotate(fmt(v), (x, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=13.5, color=INK)
    ax.set_xticks(XPOS)
    ax.set_xticklabels(MODELS, fontsize=14)
    ax.set_xlim(-0.8, 8.55)
    ax.set_ylim(*ylim)
    ax.set_yticks(yt)
    ax.set_yticklabels(ytl)
    trans = ax.get_xaxis_transform()
    for xc, lab in GROUPS:
        ax.text(xc, -0.19, lab.replace(" band withheld", " band"), transform=trans,
                ha="center", va="top", fontsize=15, color=INK2)
    ax.text(0, 1.14, title, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=19, fontweight="bold", color=INK)
    ax.text(0, 1.065, sub, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=14, color=INK2)

fig.legend(handles=[Patch(facecolor=BLUE, label="Predicted from neighbors"),
                    Patch(facecolor=ORANGE, label="Copy nearest kept color")],
           loc="upper right", bbox_to_anchor=(0.985, 1.0), ncol=2, frameon=False,
           fontsize=15, handlelength=1.1, handleheight=1.0, columnspacing=1.8,
           labelcolor=INK)
fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.22, wspace=0.2)
fig.savefig("mary_slide2_bars.png", dpi=200, facecolor="white")
print("done")
