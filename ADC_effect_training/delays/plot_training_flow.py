"""Talk figures for the coupled delay + SoftRouter training.

Two diagrams:
  training_flow_forward.png  - the forward pass, with the gradient path drawn
                               underneath and the break at the delay stage marked.
  training_flow_loop.png     - the per-epoch alternating loop between the learned
                               thresholds and the LUT delay.

Drawn at slide scale: few words per box, large type, readable from a room.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))

LEARNED = "#1f77b4"      # blue: carries a gradient
FIXED = "#7f7f7f"        # grey: no gradient
GRAD = "#d62728"         # red: the backward path
REFRESH = "#2ca02c"      # green: the once-per-epoch refresh


def box(ax, x, y, w, h, title, sub, color, lw=2.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=lw, edgecolor=color, facecolor=color + "18"))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color="#222222")
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                fontsize=9.5, color="#444444")


def arrow(ax, x0, y0, x1, y1, color, lw=2.0, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, lw=lw,
                                 color=color, linestyle=ls, mutation_scale=16,
                                 connectionstyle=f"arc3,rad={rad}"))


def forward_figure():
    fig, ax = plt.subplots(figsize=(17, 6.4))
    ax.set_xlim(0, 17); ax.set_ylim(0, 6.4); ax.axis("off")

    W, H, Y = 2.25, 1.25, 3.5
    stages = [
        (0.30, "Waveform", "16x16x71, mV", FIXED),
        (2.95, "Delay shift", "per pixel, from LUT", FIXED),
        (5.60, "SoftRouter", "2 of 71 slices", LEARNED),
        (8.25, "SoftDigitization", "3 thresholds -> 4 levels", LEARNED),
        (10.90, "12.5 ns window", "cap the level", FIXED),
        (13.55, "Conv2D", "x, y, cot a, cot b", LEARNED),
    ]
    for x, t, s, c in stages:
        box(ax, x, Y, W, H, t, s, c)
    for i in range(len(stages) - 1):
        arrow(ax, stages[i][0] + W, Y + H / 2, stages[i + 1][0] - 0.06, Y + H / 2, "#333333")

    # loss
    box(ax, 13.55, Y + 1.85, W, 0.85, "NLL + MDMM", "", LEARNED, lw=1.8)
    arrow(ax, 14.68, Y + H, 14.68, Y + 1.85 - 0.04, "#333333")

    # ---- backward path, drawn underneath, right to left
    gy = 2.25
    arrow(ax, 14.68, Y - 0.06, 14.68, gy, GRAD, ls=(0, (5, 3)))
    arrow(ax, 14.60, gy, 9.44, gy, GRAD, ls=(0, (5, 3)))
    arrow(ax, 9.38, gy, 6.73, gy, GRAD, ls=(0, (5, 3)))
    for cx in (14.68, 9.38, 6.73):
        arrow(ax, cx, gy, cx, Y - 0.06, GRAD, ls=(0, (5, 3)))
    ax.text(11.9, gy - 0.33, "gradients", fontsize=11, color=GRAD,
            ha="center", fontweight="bold")

    # the break
    bx = 5.20
    arrow(ax, 6.67, gy, bx + 0.42, gy, GRAD, ls=(0, (5, 3)))
    ax.plot([bx, bx + 0.40], [gy - 0.26, gy + 0.26], color=GRAD, lw=3.2)
    ax.plot([bx, bx + 0.40], [gy + 0.26, gy - 0.26], color=GRAD, lw=3.2)
    ax.text(bx + 0.20, gy - 0.62, "stop_gradient", fontsize=10.5, color=GRAD,
            ha="center", fontweight="bold")
    ax.text(bx + 0.20, gy - 1.00, "d is not learned", fontsize=9.5, color="#444444",
            ha="center")

    # ---- once-per-epoch refresh: thresholds back to the delay stage
    ry = 5.55
    arrow(ax, 9.38, Y + H + 0.04, 9.38, ry, REFRESH, ls=(0, (1.5, 2.5)))
    arrow(ax, 9.38, ry, 4.14, ry, REFRESH, ls=(0, (1.5, 2.5)))
    arrow(ax, 4.14, ry, 4.14, Y + H + 0.04, REFRESH, ls=(0, (1.5, 2.5)))
    ax.text(6.76, ry + 0.22, "once per epoch: new thresholds -> new delays",
            fontsize=11, color=REFRESH, ha="center", fontweight="bold")

    ax.text(0.30, 1.05, "Blue carries a gradient.  Grey does not.",
            fontsize=10.5, color="#444444")
    fig.suptitle("Coupled training: where the gradients go, and where they stop",
                 fontsize=15, y=0.97)
    out = os.path.join(HERE, "training_flow_forward.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved to {out}")


def loop_figure():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")

    box(ax, 0.6, 3.0, 3.6, 1.3, "Train one epoch", "delay held fixed", LEARNED)
    box(ax, 6.8, 3.0, 3.6, 1.3, "Thresholds move", "SoftDigitization learns", LEARNED)
    box(ax, 6.8, 0.7, 3.6, 1.3, "Look up new delays", "interpolated LUT", FIXED)
    box(ax, 0.6, 0.7, 3.6, 1.3, "Cache per-pixel d", "one float per pixel", FIXED)

    arrow(ax, 4.25, 3.65, 6.74, 3.65, "#333333")
    arrow(ax, 8.60, 2.96, 8.60, 2.05, "#333333")
    arrow(ax, 6.74, 1.35, 4.26, 1.35, "#333333")
    arrow(ax, 2.40, 2.05, 2.40, 2.96, "#333333")

    ax.text(5.5, 2.15, "alternating\noptimisation", fontsize=12, ha="center",
            va="center", color="#444444", fontweight="bold")
    fig.suptitle("Each pass: thresholds and delays take turns", fontsize=15, y=0.98)
    out = os.path.join(HERE, "training_flow_loop.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved to {out}")


if __name__ == "__main__":
    forward_figure()
    loop_figure()
