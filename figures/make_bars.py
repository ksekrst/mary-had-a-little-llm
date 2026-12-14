"""Slide 1 figure: one shade and a 30-degree band withheld, layer 0, 140 chromatic colors.

Numbers copied from the mary_plus run logs.
"""
from decimal import Decimal, ROUND_HALF_UP

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def r1(v):
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# order inside each panel: (one shade: BLIP-2, Qwen), (30 band: BLIP-2, Qwen)
WORD = {"pred": [94, 94, 81, 85], "copy": [84, 81, 64, 63]}
SHADE = {"pred": [3.15, 2.15, 13.13, 7.50], "copy": [10.60, 10.61, 18.80, 18.81]}
XPOS = [0, 1.2, 2.9, 4.1]
MODELS = ["BLIP-2", "Qwen", "BLIP-2", "Qwen"]
W = 0.4
GAP = 0.04

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17})
fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.9))

panels = [
    (axes[0], WORD, "Right color word", "higher is better",
     lambda v: f"{v:.0f}%", (0, 104), [0, 25, 50, 75, 100],
     ["0%", "25%", "50%", "75%", "100%"]),
    (axes[1], SHADE, "Shade error (ΔE)", "lower is better",
     r1, (0, 22), [0, 5, 10, 15, 20], ["0", "5", "10", "15", "20"]),
]

for ax, d, title, sub, fmt, ylim, yt, ytl in panels:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors=INK2)
    for key, col, off in (("pred", BLUE, -(W + GAP) / 2), ("copy", ORANGE, (W + GAP) / 2)):
        xs = [x + off for x in XPOS]
        ax.bar(xs, d[key], width=W, color=col, linewidth=0, zorder=3)
        for x, v in zip(xs, d[key]):
            ax.annotate(fmt(v), (x, v), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=14, color=INK)
    ax.set_xticks(XPOS)
    ax.set_xticklabels(MODELS)
    ax.set_xlim(-0.65, 4.75)
    ax.set_ylim(*ylim)
    ax.set_yticks(yt)
    ax.set_yticklabels(ytl)
    trans = ax.get_xaxis_transform()
    for xc, lab in ((0.6, "random shades withheld"), (3.5, "30° band withheld")):
        ax.text(xc, -0.2, lab, transform=trans, ha="center", va="top",
                fontsize=15, color=INK2)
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
fig.savefig("mary_slide1_bars.png", dpi=200, facecolor="white")
print("done")
