"""Slide figures for the Mary results: layer 0, 140 chromatic colors.

Numbers are copied from the mary_plus run logs
(plus_blip_20261214_022710, plus_qwen_20261214_031644).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from decimal import Decimal, ROUND_HALF_UP


def r1(v):
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

X = [0, 1, 2, 3, 4]
XLAB = ["random\nshades", "30°", "90°", "150°", "210°"]

DATA = {
    "BLIP-2": {
        "shade": {"pred": [3.15, 13.13, 55.43, 89.83, 98.17],
                  "copy": [10.60, 18.80, 34.91, 47.19, 51.90],
                  "floor": 72.37},
        "word": {"pred": [94, 81, 34, 12, 4],
                 "copy": [84, 64, 41, 29, 18],
                 "floor": 0},
    },
    "Qwen2.5-VL-3B": {
        "shade": {"pred": [2.15, 7.50, 38.70, 76.44, 79.13],
                  "copy": [10.61, 18.81, 34.91, 47.19, 51.90],
                  "floor": 64.83},
        "word": {"pred": [94, 85, 39, 16, 24],
                 "copy": [81, 63, 33, 25, 18],
                 "floor": 1},
    },
}

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def figure(metric, ylabel, fname, fmt, floor_name):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17})
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.9), sharey=True)
    for ax, (model, d) in zip(axes, DATA.items()):
        m = d[metric]
        ax.set_facecolor("white")
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=INK2)

        # reference line: gray image, nothing overwritten
        ax.axhline(m["floor"], color=INK2, linewidth=1.5, dashes=(6, 4), zorder=1)
        va, dy = ("bottom", 1.5) if metric == "shade" else ("bottom", 1.5)
        ax.text(-0.28, m["floor"] + dy, f"{floor_name}  {fmt(m['floor'])}",
                color=INK2, fontsize=13, ha="left", va=va)

        for key, col in (("copy", ORANGE), ("pred", BLUE)):
            ax.plot(X, m[key], color=col, linewidth=2.6, marker="o", markersize=9,
                    markeredgecolor="white", markeredgewidth=2,
                    solid_capstyle="round", solid_joinstyle="round", zorder=3)

        # values at the two cases that pass (one shade, 30 degrees)
        for i in (0, 1):
            hi_key = "copy" if m["copy"][i] > m["pred"][i] else "pred"
            lo_key = "pred" if hi_key == "copy" else "copy"
            ax.annotate(fmt(m[hi_key][i]), (X[i], m[hi_key][i]), xytext=(0, 11),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=14, color=INK)
            lo_xy, lo_ha = ((-8, -9), "right") if (metric == "word" and i == 1) else ((0, -11), "center")
            ax.annotate(fmt(m[lo_key][i]), (X[i], m[lo_key][i]), xytext=lo_xy,
                        textcoords="offset points", ha=lo_ha, va="top",
                        fontsize=14, color=INK)

        # series names at the line ends; split vertically when the ends are close
        close = abs(m["pred"][-1] - m["copy"][-1]) < 16
        hi = "pred" if m["pred"][-1] > m["copy"][-1] else "copy"
        for key, name in (("pred", "Predicted from\nneighbors"),
                          ("copy", "Copy nearest\nkept color")):
            va, dy = "center", 0
            if close:
                va, dy = ("bottom", -7) if key == hi else ("top", 7)
            ax.annotate(f"{name}  {fmt(m[key][-1])}", (X[-1], m[key][-1]),
                        xytext=(12, dy), textcoords="offset points",
                        ha="left", va=va, fontsize=14, color=INK,
                        annotation_clip=False)

        ax.set_title(model, loc="left", fontsize=19, color=INK, pad=14,
                     fontweight="bold")
        ax.set_xticks(X)
        ax.set_xticklabels(XLAB)
        ax.set_xlim(-0.3, 4.08)
        ax.set_xlabel("Width of the withheld hue band", color=INK2, labelpad=8)
        if metric == "shade":
            ax.set_ylim(-8, 108)
            ax.set_yticks([0, 25, 50, 75, 100])
        else:
            ax.set_ylim(-10, 108)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel(ylabel, color=INK2, labelpad=10, fontsize=15)
    fig.subplots_adjust(left=0.092, right=0.845, top=0.88, bottom=0.2, wspace=0.62)
    fig.savefig(fname, dpi=200, facecolor="white")
    plt.close(fig)


figure("shade", "Shade error, ΔE (lower is better)",
       "mary_results_shade.png",
       r1, "Gray image alone")
figure("word", "Right color word (higher is better)",
       "mary_results_word.png",
       lambda v: f"{v:.0f}%", "Gray image alone")
print("done")
