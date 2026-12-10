"""Beginner-level talk figures for how these layers are trained.

  gradient_descent.png  - a loss curve, the slope at a point, and the steps
                          that slope produces. "Which way is downhill?"
  hard_vs_soft.png      - a comparator's hard step has zero slope everywhere,
                          so it blocks learning; the annealed soft version
                          has a slope to follow and sharpens into the step.

Drawn at slide scale: large type, few labels, readable from a room.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ACC = "#1f77b4"
GRAD = "#d62728"
MUTED = "#7f7f7f"


def loss(x):
    return 0.08 * (x - 1.2) ** 2 + 0.6


def descent_figure():
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.linspace(-6.5, 8.5, 400)
    ax.plot(x, loss(x), color=ACC, lw=3, zorder=2)

    # successive steps, each one proportional to the local slope
    p = -5.6
    for i in range(5):
        g = 0.16 * (p - 1.2)
        nxt = p - 1.9 * g
        ax.annotate("", xy=(nxt, loss(nxt)), xytext=(p, loss(p)),
                    arrowprops=dict(arrowstyle="-|>", lw=2.4, color=GRAD,
                                    shrinkA=6, shrinkB=6))
        ax.plot([p], [loss(p)], "o", color=GRAD, ms=11, zorder=4)
        p = nxt
    ax.plot([p], [loss(p)], "o", color=GRAD, ms=11, zorder=4)

    # the slope at the first point, drawn as a tangent
    p0 = -5.6
    g0 = 0.16 * (p0 - 1.2)
    tx = np.array([p0 - 2.0, p0 + 2.0])
    ax.plot(tx, loss(p0) + g0 * (tx - p0), color=MUTED, lw=2, ls="--", zorder=3)
    ax.annotate("the slope here tells you\nwhich way is downhill",
                xy=(p0 + 1.3, loss(p0) + g0 * 1.3), xytext=(-3.0, 5.3),
                fontsize=14, color="#333333", ha="left",
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))

    ax.annotate("each step is proportional\nto the slope, so steps shrink\nnear the bottom",
                xy=(1.9, loss(1.9) + 0.12), xytext=(3.4, 3.4), fontsize=14,
                color="#333333",
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))

    ax.set_xlabel("a number the network can change\n(a threshold, a weight, a slice logit)",
                  fontsize=14)
    ax.set_ylabel("loss: how wrong we are", fontsize=14)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylim(0, 6.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle("Gradient descent: follow the slope downhill", fontsize=17, y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(HERE, "gradient_descent.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved to {out}")


def hard_vs_soft_figure():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    v = np.linspace(-3, 3, 1000)
    ks = [(1.0, "#9ecae1"), (5.0, "#4292c6"), (67.0, "#08519c")]

    ax = axes[0]
    ax.step(v, (v > 0).astype(float), where="mid", color=GRAD, lw=3,
            label="real comparator")
    for k, c in ks:
        ax.plot(v, 1 / (1 + np.exp(-k * v)), color=c, lw=2.4, label=f"soft, k = {k:g}")
    ax.set_title("What the layer computes", fontsize=15)
    ax.set_xlabel("signal above / below threshold", fontsize=13)
    ax.set_ylabel("output", fontsize=13)
    ax.legend(fontsize=11, loc="upper left")

    ax = axes[1]
    ax.plot(v, np.zeros_like(v), color=GRAD, lw=3.5, zorder=6, label="real comparator: slope = 0")
    for k, c in ks:
        s = 1 / (1 + np.exp(-k * v))
        ax.plot(v, k * s * (1 - s), color=c, lw=2.4, label=f"soft, k = {k:g}")
    ax.set_title("The slope the optimizer can follow", fontsize=15)
    ax.set_xlabel("signal above / below threshold", fontsize=13)
    ax.set_ylabel("slope", fontsize=13)
    ax.set_ylim(-0.5, 5)
    ax.legend(fontsize=11, loc="upper left")
    ax.annotate("flat everywhere:\nnothing to learn from", xy=(1.5, 0.05),
                xytext=(0.6, 2.6), fontsize=13, color=GRAD,
                arrowprops=dict(arrowstyle="-|>", color=GRAD, lw=1.8))

    for a in axes:
        a.grid(True, alpha=0.25)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle("A comparator has no slope, so we train a smoothed stand-in and sharpen it",
                 fontsize=16, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(HERE, "hard_vs_soft.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved to {out}")


if __name__ == "__main__":
    descent_figure()
    hard_vs_soft_figure()
