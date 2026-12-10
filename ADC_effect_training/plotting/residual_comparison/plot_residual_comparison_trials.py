"""Two trial layouts for showing the comparator-delay row alongside everything else.

The delay condition's residuals are 3-30x wider than any other condition's (worst
in the angles: +-5 deg vs -100..+150 deg), so on one shared axis it rescales every
panel and compresses the other eight conditions into dots on the zero line. These
are the two candidate fixes, for comparison against the plain single-axis version:

  8panel -- per quantity, TWO continuous axes side by side: a zoomed one scaled to
            the non-delay conditions, and a full-range one. Every row appears in
            both. Nothing is cut out; the same data is shown twice at two scales.

  broken -- per quantity, ONE axis split into three segments with the middle
            covering the non-delay range and the outer two the delay tails, with
            break marks between. More compact, but the delay bars SPAN zero, so
            they cross the breaks rather than sitting beyond them -- which is
            exactly the case broken axes handle badly. Included so that can be
            judged by eye rather than argued about.

Reuses row_geometry() and draw_panel() from plot_residual_comparison.py so the
row order, spacing, grouping boxes and marker styling stay identical across all
three figures.

Usage: python plot_residual_comparison_trials.py [8panel|broken|both]
"""
import contextlib
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_residual_comparison import (ARCHS, ARCH_LABELS, DATASET_LABELS, GROUP_COLORS,
                                      GROUP_ORDER, QUANTITIES, VARIANTS, VARIANT_LABELS,
                                      VARIANT_MARKERS, VARIANT_Y_OFFSETS, draw_panel,
                                      load, row_geometry)

here = os.path.dirname(os.path.abspath(__file__))
# Conditions whose residuals are far wider than the rest, and which the zoomed
# panels therefore scale themselves to exclude.
DELAY_CONDITIONS = {"no_noise_delay", "no_noise_delay_retimed"}


def assert_distinct_colors(groups, where):
    """Two rows sharing a colour is unreadable, and silently so. Fail instead."""
    seen = {}
    for g in groups:
        c = GROUP_COLORS[g]
        if c in seen:
            raise SystemExit(f"{where}: colour {c!r} used by both {seen[c]} and {g}")
        seen[c] = g


def get_data():
    d = {"pixelav": load("pixelav_3sr"), "pixelav_matched": load("pixelav_matched"),
         "pixelav_matched_noisy": load("pixelav_matched_noisy"),
         "frontend": load("frontend"), "no_noise": load("no_noise")}
    # pick up every delay condition without having to list them twice
    for c in DELAY_CONDITIONS:
        d[c] = load(c)
    return d


def get_groups(data):
    return [g for g in GROUP_ORDER if g[0] in ARCHS and
            any(v in data[g[1]].get(g[0], {}) for v in VARIANTS)]


def x_extent(quantity, groups_subset, data, pad=0.08):
    """Widest span of markers, 68% bars and sigma bands over a subset of rows."""
    lo, hi = float("inf"), float("-inf")
    for arch, dataset in groups_subset:
        for stats in data[dataset].get(arch, {}).values():
            m = stats[f"mean_{quantity}"]
            lo = min(lo, m - stats[f"down68_{quantity}"])
            hi = max(hi, m + stats[f"up68_{quantity}"])
            us, ds = stats.get(f"mean_upsigma{quantity}"), stats.get(f"mean_downsigma{quantity}")
            if us is not None and ds is not None:
                lo, hi = min(lo, m - ds), max(hi, m + us)
    span = hi - lo
    return lo - pad * span, hi + pad * span


def add_legends(fig, groups, title, y_anchor=1.01, row_h=0.24):
    """Legends sit just above y_anchor (figure coords) and grow upward; the title
    clears whichever is taller. y_anchor < 1 keeps everything inside the canvas,
    which matters when the axes do not run to the figure top."""
    gh = [plt.Line2D([0], [0], color=GROUP_COLORS[g], lw=2,
                     label=f"{ARCH_LABELS[g[0]]}, {DATASET_LABELS[g[1]]}") for g in groups]
    vh = [plt.Line2D([0], [0], marker=VARIANT_MARKERS[v], color="black",
                     linestyle="", label=VARIANT_LABELS[v]) for v in VARIANTS]
    leg = fig.legend(handles=gh, loc="lower left", ncol=2,
                     bbox_to_anchor=(0.02, y_anchor), frameon=False)
    fig.add_artist(leg)
    fig.legend(handles=vh, loc="lower right", ncol=1,
               bbox_to_anchor=(0.98, y_anchor), frameon=False)
    fig_h = 0.7 * len(groups) + 2
    rows = max((len(gh) + 1) // 2, len(vh))
    fig.suptitle(title, y=y_anchor + (rows * row_h + 0.12) / fig_h)


def make_8panel(data, groups, geom):
    """Per quantity, a zoomed and a full-range axis sitting as one visual unit.

    The pair members are butted together (no wspace) and share top/bottom spines,
    so each quantity reads as one box split by a scale change rather than as two
    unrelated panels; the gaps between quantities come from narrow empty spacer
    columns in the gridspec. A dotted rectangle around each pair reinforces it,
    matching the grouping boxes already used on the rows.
    """
    y_positions, boxes, dividers = geom
    non_delay = [g for g in groups if g[1] not in DELAY_CONDITIONS]

    fig = plt.figure(figsize=(24, 0.7 * len(groups) + 2))
    # 4 pairs of panels separated by 3 narrow spacer columns
    gs = fig.add_gridspec(1, 11, width_ratios=[1, 1, 0.35] * 3 + [1, 1], wspace=0.0,
                          left=0.03, right=0.995, bottom=0.11, top=0.855)

    pairs = []
    first = None
    for qi, (quantity, xlabel) in enumerate(QUANTITIES):
        c0 = 3 * qi
        ax_zoom = fig.add_subplot(gs[0, c0], sharey=first)
        ax_full = fig.add_subplot(gs[0, c0 + 1], sharey=first or ax_zoom)
        first = first or ax_zoom
        for ax, scope in ((ax_zoom, "zoom"), (ax_full, "full")):
            draw_panel(ax, quantity, groups, y_positions, data, boxes, dividers)
            if scope == "zoom":
                ax.set_xlim(*x_extent(quantity, non_delay, data))
            else:
                ax.margins(x=0.08)
            ax.set_xlabel(f"{xlabel}\n({scope})", fontsize=9)
        ax_full.tick_params(labelleft=False)
        # the zoom panel's last tick and the full panel's first would otherwise
        # nearly touch across the shared seam
        ax_zoom.set_xticks(ax_zoom.get_xticks()[:-1])
        ax_zoom.set_xlim(*x_extent(quantity, non_delay, data))
        pairs.append((ax_zoom, ax_full))

    first.set_ylim(min(y_positions) - 0.8, max(y_positions) + 0.8)
    add_legends(fig, groups, "Residual comparison -- trial A: zoomed + full axis per quantity",
                y_anchor=0.875, row_h=0.20)

    # dotted box round each pair, drawn in figure coords once positions are final
    fig.canvas.draw()
    for ax_zoom, ax_full in pairs:
        b0, b1 = ax_zoom.get_position(), ax_full.get_position()
        pad = 0.004
        fig.add_artist(plt.Rectangle(
            (b0.x0 - pad, b0.y0 - pad), (b1.x1 - b0.x0) + 2 * pad, b0.height + 2 * pad,
            transform=fig.transFigure, fill=False, edgecolor="dimgray",
            linestyle=":", linewidth=1.3, alpha=0.6, zorder=5))

    out = os.path.join(here, "residual_comparison_8panel.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved to {out}")


POSTER_TITLE = ("Residuals across the simulation chain: "
                "raw charge, front-end effects, and comparator delay")
POSTER_TITLE_NODELAY = ("Residuals across the simulation chain: "
                        "raw charge and front-end effects")
# EVERYTHING poster-specific lives here rather than in plot_residual_comparison,
# so the other four figures keep the behaviour they had. The overrides below are
# applied to the shared dicts only for the duration of the poster render and then
# undone, which is also what lets the poster carry a row the shared GROUP_ORDER
# does not know about.
#
# Row order: where a noisy and a no-noise run exist for the same dataset, the
# noisy one sits directly above, and the family map below boxes them together.
# ("max_2dconv", "frontend") is absent deliberately: no noisy Conv2D row.
POSTER_GROUP_ORDER = [
    ("max_2dconv", "pixelav"),
    ("transformer", "pixelav"),
    ("transformer", "pixelav_matched_noisy"),
    ("transformer", "pixelav_matched"),
    ("max_2dconv", "pixelav_matched"),
    ("transformer", "frontend"),
    ("transformer", "no_noise"),
    ("max_2dconv", "no_noise"),
    ("max_2dconv", "no_noise_delay"),
    ("max_2dconv", "no_noise_delay_retimed"),
]
POSTER_CONDITION_FAMILY = {
    "frontend": "frontend",
    "no_noise": "frontend",
    "pixelav_matched": "pixelav_matched",
    "pixelav_matched_noisy": "pixelav_matched",
}
# tab:orange is free here because the noisy Conv2D row is dropped, and it is the
# one hue far from both tab:blue (ViT corr_noise, which the poster keeps) and the
# retimed row. mediumvioletred replaces tab:brown on the retimed row, which would
# otherwise collide with ("transformer", "pixelav_matched").
POSTER_COLOR_OVERRIDES = {
    ("transformer", "pixelav_matched_noisy"): "tab:gray",
    ("max_2dconv", "no_noise_delay"): "tab:orange",
    ("max_2dconv", "no_noise_delay_retimed"): "mediumvioletred",
}
POSTER_LABEL_OVERRIDES = {
    # Matches the underscore style the other conditions use (corr_noise,
    # no_noise), so the noise model is the only thing the tag names.
    "pixelav_matched_noisy": "pixelAV-matched, iid_noise",
    # 3.2 ns is not an arbitrary shift: it is the per-pixel median delay (3.117)
    # rounded to the 200 ps grid, which is the whole reason this row is the
    # re-timing comparison rather than one point on a scan.
    "no_noise_delay_retimed":
        "Frontend effects, no_noise + delay (readout +3.2 ns, median delay)",
}
# Poster geometry, in INCHES rather than figure fractions, so that changing the
# row height stretches the panels and leaves the surrounding chrome alone. The
# values are the ones the 0.7-row layout produced, carried over unchanged.
# Inches of AXES per data unit. residual_comparison.png fits a 6.5-unit span
# into roughly 6.5 in of axes, so 1.0 reproduces its visual spacing. Keying the
# height off the data span rather than the row count is what keeps that true:
# tightening the noise pairs shrinks the span, and a count-based height would
# then stretch everything to fill the same canvas.
POSTER_IN_PER_UNIT = 1.0
# The tightly-spaced rows now carry different colours per row rather than shades
# of one, so their translucent sigma bands overlap visibly where they used to
# blend. Open both 0.15 steps (the within-row variant offsets, and the noise
# pair) by the same factor so the bands clear each other. Poster only; the
# shared VARIANT_Y_OFFSETS is restored afterwards.
POSTER_GAP_SCALE = 1.4
POSTER_VARIANT_Y_OFFSETS = [round(v * POSTER_GAP_SCALE, 3) for v in VARIANT_Y_OFFSETS]
BAND_IN = 1.104          # reserved above the axes for the legends
GRID_WIDTH = 20.0        # 2x2 layout: half the width per quantity, not a quarter
GRID_BAND_IN = 1.5       # its legend runs 4 rows at 2 columns, so a deeper band
BOTTOM_IN = 0.69         # below the axes for the x labels
LEGEND_DROP_IN = 0.1035  # legend top, below the figure top
TITLE_RISE_IN = 0.2415   # title baseline, above the figure top


@contextlib.contextmanager
def poster_overrides(enabled):
    """Patch the shared colour/label dicts for the poster render only.

    The new pixelav_matched_noisy row has no entry in either shared dict, and
    draw_panel looks colours up by key, so without this the poster cannot draw a
    row the other figures do not have.
    """
    if not enabled:
        yield
        return
    missing = object()
    saved_c = {k: GROUP_COLORS.get(k, missing) for k in POSTER_COLOR_OVERRIDES}
    saved_l = {k: DATASET_LABELS.get(k, missing) for k in POSTER_LABEL_OVERRIDES}
    saved_v = list(VARIANT_Y_OFFSETS)
    GROUP_COLORS.update(POSTER_COLOR_OVERRIDES)
    DATASET_LABELS.update(POSTER_LABEL_OVERRIDES)
    # In place, since draw_panel reads the shared module's own list object.
    VARIANT_Y_OFFSETS[:] = POSTER_VARIANT_Y_OFFSETS
    try:
        yield
    finally:
        VARIANT_Y_OFFSETS[:] = saved_v
        for d, saved in ((GROUP_COLORS, saved_c), (DATASET_LABELS, saved_l)):
            for k, v in saved.items():
                if v is missing:
                    d.pop(k, None)
                else:
                    d[k] = v


def poster_row_geometry(groups, data):
    """row_geometry, but grouping by condition FAMILY instead of by dataset.

    A noisy run and its no-noise counterpart are one family, so they share a box
    instead of the noisy row standing alone. Boxes span maximal runs of a family
    rather than adjacent pairs, since a three-row family would otherwise draw two
    overlapping boxes.
    """
    # NORMAL_GAP and PAIR_GAP are residual_comparison.png's own values, and
    # POSTER_ROW_H matches its row height, so the scale is the same. The one
    # addition is NOISE_GAP: a noisy run and its no-noise twin at the SAME
    # architecture sit 0.15 apart, which is the step VARIANT_Y_OFFSETS uses
    # between digitized and quantized, so a noise pair reads like two variants
    # of one row. Two architectures at one condition keep PAIR_GAP.
    # NOISE_GAP tracks the (scaled) variant step, so the two close cases stay
    # equal to each other however POSTER_GAP_SCALE is set.
    NOISE_GAP = abs(VARIANT_Y_OFFSETS[2] - VARIANT_Y_OFFSETS[3])
    NORMAL_GAP, PAIR_GAP, BOX_PAD = 1.0, 0.5, 0.12
    fams = [POSTER_CONDITION_FAMILY.get(g[1], g[1]) for g in groups]
    cur_y = float(len(groups))
    y_positions = [cur_y]
    for i in range(1, len(groups)):
        if fams[i] != fams[i - 1]:
            cur_y -= NORMAL_GAP
        elif groups[i][0] == groups[i - 1][0]:
            cur_y -= NOISE_GAP
        else:
            cur_y -= PAIR_GAP
        y_positions.append(cur_y)

    row_marker_ys = []
    for (arch, dataset), y0 in zip(groups, y_positions):
        present = data[dataset].get(arch, {})
        row_marker_ys.append([y0 + VARIANT_Y_OFFSETS[i]
                              for i, v in enumerate(VARIANTS) if v in present])

    group_boxes, divider_ys, boxed = [], [], set()
    for gi, ys in enumerate(row_marker_ys):
        if len(ys) == 4:                       # the full four-variant reference row
            group_boxes.append((min(ys) - BOX_PAD, max(ys) + BOX_PAD))
            divider_ys.append(y_positions[gi])
            boxed.add(gi)
    i = 0
    while i < len(groups):
        j = i
        while j + 1 < len(groups) and fams[j + 1] == fams[i]:
            j += 1
        run = [k for k in range(i, j + 1) if row_marker_ys[k]]
        if len(run) > 1:
            ys = [y for k in run for y in row_marker_ys[k]]
            group_boxes.append((min(ys) - BOX_PAD, max(ys) + BOX_PAD))
            boxed.update(run)
        i = j + 1
    for gi, ys in enumerate(row_marker_ys):    # a lone row still gets its own box
        if ys and gi not in boxed:
            group_boxes.append((min(ys) - BOX_PAD, max(ys) + BOX_PAD))
    return y_positions, group_boxes, divider_ys


def make_poster_plain(data, groups, geom):
    """Poster styling and row grouping, delay rows removed, single axis per quantity.

    The broken axis exists only because the delay residuals are 3-30x wider than
    everything else. With those rows gone there is nothing to break for, so this
    draws one ordinary axis per quantity and keeps the rest of the poster
    treatment: row order, family clubbing, colours, labels and legend band.
    """
    y_positions, boxes, dividers = geom
    span = max(y_positions) - min(y_positions)
    fig_h = span * POSTER_IN_PER_UNIT + BAND_IN + BOTTOM_IN

    fig, axes = plt.subplots(1, 4, figsize=(20, fig_h), sharey=True)
    fig.subplots_adjust(left=0.035, right=0.99, bottom=BOTTOM_IN / fig_h,
                        top=1 - BAND_IN / fig_h, wspace=0.12)
    for ax, (quantity, xlabel) in zip(axes, QUANTITIES):
        draw_panel(ax, quantity, groups, y_positions, data, boxes, dividers)
        ax.set_xlim(*x_extent(quantity, groups, data))
        ax.set_xlabel(xlabel)
    axes[0].set_ylim(min(y_positions) - 0.8, max(y_positions) + 0.8)

    gh = [plt.Line2D([0], [0], color=GROUP_COLORS[g], lw=2.5,
                     label=f"{ARCH_LABELS[g[0]]}, {DATASET_LABELS[g[1]]}") for g in groups]
    vh = [plt.Line2D([0], [0], marker=VARIANT_MARKERS[v], color="black",
                     linestyle="", label=VARIANT_LABELS[v]) for v in VARIANTS]
    leg_y = 1 - LEGEND_DROP_IN / fig_h
    leg = fig.legend(handles=gh, loc="upper left", ncol=2, fontsize=11,
                     columnspacing=1.2, bbox_to_anchor=(0.02, leg_y), frameon=False)
    fig.add_artist(leg)
    fig.legend(handles=vh, loc="upper right", ncol=1, fontsize=11,
               columnspacing=1.2, bbox_to_anchor=(0.99, leg_y), frameon=False)
    fig.suptitle(POSTER_TITLE_NODELAY, y=1 + TITLE_RISE_IN / fig_h, fontsize=16)
    out = os.path.join(here, "residual_comparison_poster_thinstat.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved to {out}")


def make_poster_grid(data, groups, geom, qcols=2):
    """Poster layout with the quantities on a grid instead of one long strip.

    Rx/Ry on the top row, the two angles below. Each quantity keeps its own
    three broken-axis segments, so the only change is where the four quantity
    blocks sit. Narrower and taller than the 1x4 strip, which suits a poster
    column, and each block gets about half the figure width rather than a
    quarter, so the segments are not squeezed.
    """
    y_positions, boxes, dividers = geom
    non_delay = [g for g in groups if g[1] not in DELAY_CONDITIONS]
    qrows = -(-len(QUANTITIES) // qcols)
    span = max(y_positions) - min(y_positions)
    axes_h = span * POSTER_IN_PER_UNIT
    fig_h = qrows * (axes_h + BOTTOM_IN) + GRID_BAND_IN

    fig = plt.figure(figsize=(GRID_WIDTH, fig_h))
    gs = fig.add_gridspec(qrows, 3 * qcols, width_ratios=[1, 3, 1] * qcols,
                          wspace=0.06, hspace=BOTTOM_IN / axes_h,
                          left=0.035, right=0.99,
                          bottom=BOTTOM_IN / fig_h, top=1 - GRID_BAND_IN / fig_h)

    first = None
    for qi, (quantity, xlabel) in enumerate(QUANTITIES):
        r, c0 = divmod(qi, qcols)
        c_lo, c_hi = x_extent(quantity, non_delay, data)
        f_lo, f_hi = x_extent(quantity, groups, data)
        segs = [(min(f_lo, c_lo), c_lo), (c_lo, c_hi), (c_hi, max(f_hi, c_hi))]
        trio = []
        for si, (lo, hi) in enumerate(segs):
            ax = fig.add_subplot(gs[r, 3 * c0 + si], sharey=first)
            first = first or ax
            draw_panel(ax, quantity, groups, y_positions, data, boxes, dividers)
            ax.set_xlim(lo, hi)
            if si:
                ax.tick_params(labelleft=False)
            trio.append(ax)
        for left, right in ((trio[0], trio[1]), (trio[1], trio[2])):
            left.spines["right"].set_visible(False)
            right.spines["left"].set_visible(False)
            for ax, xpos in ((left, 1.0), (right, 0.0)):
                kw = dict(transform=ax.transAxes, color="k", clip_on=False, lw=1)
                ax.plot((xpos - 0.03, xpos + 0.03), (-0.012, 0.012), **kw)
                ax.plot((xpos - 0.03, xpos + 0.03), (0.988, 1.012), **kw)
        trio[1].set_xlabel(xlabel)
        for ax in (trio[0], trio[2]):
            ax.tick_params(labelsize=8)
    first.set_ylim(min(y_positions) - 0.8, max(y_positions) + 0.8)

    gh = [plt.Line2D([0], [0], color=GROUP_COLORS[g], lw=2.5,
                     label=f"{ARCH_LABELS[g[0]]}, {DATASET_LABELS[g[1]]}") for g in groups]
    vh = [plt.Line2D([0], [0], marker=VARIANT_MARKERS[v], color="black",
                     linestyle="", label=VARIANT_LABELS[v]) for v in VARIANTS]
    leg_y = 1 - LEGEND_DROP_IN / fig_h
    leg = fig.legend(handles=gh, loc="upper left", ncol=2, fontsize=11,
                     columnspacing=1.2, bbox_to_anchor=(0.02, leg_y), frameon=False)
    fig.add_artist(leg)
    fig.legend(handles=vh, loc="upper right", ncol=1, fontsize=11,
               columnspacing=1.2, bbox_to_anchor=(0.99, leg_y), frameon=False)
    fig.suptitle(POSTER_TITLE, y=1 + TITLE_RISE_IN / fig_h, fontsize=16)
    out = os.path.join(here, "residual_comparison_broken_poster_grid.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved to {out}")


def make_broken(data, groups, geom, poster=False):
    """Broken axis, 3 segments per quantity.

    poster=True drops the corr_noise rows (the poster shows the no_noise chain,
    where every stage including the quantized one has been run), gives the figure
    a descriptive title instead of the trial label, and pulls the legend band down
    onto the canvas so there is no empty strip between legend and panels.
    """
    y_positions, boxes, dividers = geom
    non_delay = [g for g in groups if g[1] not in DELAY_CONDITIONS]
    if poster:
        # Height follows the data span, so a data unit is always the same number
        # of inches whatever the gaps are, and the chrome is added on top rather
        # than eating into the panels.
        span = max(y_positions) - min(y_positions)
        fig_h = span * POSTER_IN_PER_UNIT + BAND_IN + BOTTOM_IN
    else:
        fig_h = 0.7 * len(groups) + 2
    fig, axes = plt.subplots(1, 12, figsize=(26, fig_h), sharey=True,
                             gridspec_kw={"width_ratios": [1, 3, 1] * 4, "wspace": 0.06})
    for qi, (quantity, xlabel) in enumerate(QUANTITIES):
        c_lo, c_hi = x_extent(quantity, non_delay, data)
        f_lo, f_hi = x_extent(quantity, groups, data)
        segs = [(min(f_lo, c_lo), c_lo), (c_lo, c_hi), (c_hi, max(f_hi, c_hi))]
        trio = axes[3 * qi:3 * qi + 3]
        for ax, (lo, hi) in zip(trio, segs):
            draw_panel(ax, quantity, groups, y_positions, data, boxes, dividers)
            ax.set_xlim(lo, hi)
        # hide the spines either side of each break and mark it with diagonals
        for left, right in ((trio[0], trio[1]), (trio[1], trio[2])):
            left.spines["right"].set_visible(False)
            right.spines["left"].set_visible(False)
            for ax, xpos in ((left, 1.0), (right, 0.0)):
                ax.plot([xpos, xpos], [0, 1], transform=ax.transAxes, color="none")
                kw = dict(transform=ax.transAxes, color="k", clip_on=False, lw=1)
                ax.plot((xpos - 0.03, xpos + 0.03), (-0.012, 0.012), **kw)
                ax.plot((xpos - 0.03, xpos + 0.03), (0.988, 1.012), **kw)
        trio[1].set_xlabel(xlabel)
        for ax in (trio[0], trio[2]):
            ax.tick_params(labelsize=8)
    axes[0].set_ylim(min(y_positions) - 0.8, max(y_positions) + 0.8)
    if poster:
        # Reserve a top band and put the legends inside it, rather than letting
        # add_legends park them above the canvas and tight_layout pad the gap.
        # tight_layout cannot handle these axes (it warns and ignores the rect),
        # so the band is reserved explicitly. Converting inches to figure
        # fractions here is what keeps the legend band, title gap and bottom
        # margin the same absolute size whatever POSTER_ROW_H is set to.
        fig.subplots_adjust(left=0.025, right=0.99, bottom=BOTTOM_IN / fig_h,
                            top=1 - BAND_IN / fig_h, wspace=0.06)
        gh = [plt.Line2D([0], [0], color=GROUP_COLORS[g], lw=2.5,
                         label=f"{ARCH_LABELS[g[0]]}, {DATASET_LABELS[g[1]]}") for g in groups]
        vh = [plt.Line2D([0], [0], marker=VARIANT_MARKERS[v], color="black",
                         linestyle="", label=VARIANT_LABELS[v]) for v in VARIANTS]
        # 3 columns for the groups and 2 for the variants keeps both legends to
        # three rows, so the band stays shallow and clears the panel tops.
        leg_y = 1 - LEGEND_DROP_IN / fig_h
        leg = fig.legend(handles=gh, loc="upper left", ncol=3, fontsize=12,
                         columnspacing=1.4, bbox_to_anchor=(0.02, leg_y), frameon=False)
        fig.add_artist(leg)
        fig.legend(handles=vh, loc="upper right", ncol=2, fontsize=12,
                   columnspacing=1.4, bbox_to_anchor=(0.985, leg_y), frameon=False)
        fig.suptitle(POSTER_TITLE, y=1 + TITLE_RISE_IN / fig_h, fontsize=17)
        out = os.path.join(here, "residual_comparison_broken_poster.png")
    else:
        add_legends(fig, groups,
                    "Residual comparison -- trial B: broken axis (3 segments per quantity)")
        plt.tight_layout()
        out = os.path.join(here, "residual_comparison_broken.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved to {out}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    data = get_data()
    groups = get_groups(data)
    geom = row_geometry(groups, data)
    if which in ("8panel", "both"):
        make_8panel(data, groups, geom)
    if which in ("broken", "both"):
        make_broken(data, groups, geom)
    if which == "poster":
        # corr_noise is the `frontend` dataset key; dropping it leaves the
        # no_noise chain plus the raw-charge and delay comparisons.
        # Poster uses its own order, families, colours and labels; `groups` from
        # the shared GROUP_ORDER is not used here.
        with poster_overrides(True):
            pg = [g for g in POSTER_GROUP_ORDER if g[0] in ARCHS and
                  any(v in data[g[1]].get(g[0], {}) for v in VARIANTS)]
            assert_distinct_colors(pg, "poster")
            pgeom = poster_row_geometry(pg, data)
            make_broken(data, pg, pgeom, poster=True)
            make_poster_grid(data, pg, pgeom)
            # Same treatment with the delay rows dropped.
            nd = [g for g in pg if g[1] not in DELAY_CONDITIONS]
            make_poster_plain(data, nd, poster_row_geometry(nd, data))


if __name__ == "__main__":
    main()
