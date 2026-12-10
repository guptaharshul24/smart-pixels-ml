"""Which two slices each ViT_d seed commits to, epoch by epoch.

One panel per seed rather than one shared panel: three seeds x two slots is six
lines, and the quantity that matters is the SEPARATION within a seed, which a
shared axis makes impossible to read.

Reads delay_status_log.csv, written once per epoch by DelayRefreshCallback with
the committed readout (`selected_indices()`) alongside the thresholds.

Two reference lines per panel:

  slice 62  the last slice inside the 12.5 ns auto-zero window. A partner beyond
            it is capped by WindowMaxLayer, so a pair straddling this line is not
            reading two live samples.
  slice 10  the anchor every one of the collaborator's six mature cold seeds
            converged to. He measured that moving the anchor 11 -> 10 buys ~3 deg
            of sigma_alpha while stretching the separation 8 -> 13 buys only
            ~0.5 deg, so where the LOWER line sits matters more than how far
            apart the two are. Run 1 (shallow head) anchored at 32.
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = ('/home/harshul-cern/work/projects/SmartPixML/'
        'dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/'
        'shuffled_3d')
DT = 0.2             # ns per slice
N_SLICES = 71          # default; --n-slices overrides for the 101-slice arm
WINDOW_SLICE = 62    # last slice inside the 12.5 ns auto-zero window
DAS_ANCHOR = 10

C0, C1, CSEP = "#1f77b4", "#d62728", "#7f7f7f"


def load(path):
    rows = [r for r in csv.DictReader(open(path))
            if r.get('epoch') not in (None, '', 'epoch')]
    ep = np.array([int(r['epoch']) for r in rows])
    s0 = np.array([int(r['slice0']) for r in rows])
    s1 = np.array([int(r['slice1']) for r in rows])
    thr = [[float(r[f'thr{i}_mV']) for i in range(3)] for r in rows]
    return ep, np.minimum(s0, s1), np.maximum(s0, s1), thr


def is_dead(status_path):
    """A NaN run, judged from the sibling training_log.csv.

    delay_status_log.csv has no loss column, so deadness cannot be read from it.
    A NaN run's router still logs a committed pair every epoch -- it just parks
    at [0, 1], because with the loss non-finite there are no gradients to move
    it. Plotting that is worse than useless: four flat lines at the bottom of
    the axis read as a router finding something.
    """
    train_log = os.path.join(os.path.dirname(status_path), 'training_log.csv')
    if not os.path.exists(train_log):
        return False
    rows = [r for r in csv.DictReader(open(train_log))
            if r.get('epoch') not in (None, '', 'epoch')]
    if not rows:
        return False
    try:
        return not np.isfinite(float(rows[-1]['val_loss']))
    except (ValueError, KeyError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', default='trained_models_router71_delay_mdmm_vitd_perbatch_do02')
    ap.add_argument('--out', default='vitd_slices.png')
    ap.add_argument('--n-slices', type=int, default=N_SLICES,
                    help='time axis length: 71 (14.2 ns) or 101 (20.2 ns)')
    args = ap.parse_args()
    globals()['N_SLICES'] = args.n_slices
    models = os.path.join(BASE, args.campaign)

    logs = sorted(glob.glob(os.path.join(models, '*', '*-checkpoints',
                                         'delay_status_log.csv')))
    logs = [p for p in logs if len(load(p)[0]) > 1]
    logs, dead = [p for p in logs if not is_dead(p)], [p for p in logs if is_dead(p)]
    if not logs:
        raise SystemExit(f'no surviving run with data yet under {models} '
                         f'({len(dead)} NaN)')

    n = len(logs)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.4 * n), squeeze=False, sharex=True)
    axes = axes[:, 0]

    for ax, p in zip(axes, logs):
        fp = p.split('ViT_model-')[-1].split('-checkpoints')[0]
        ep, lo, hi, thr = load(p)
        sep = hi - lo

        ax.fill_between(ep, lo, hi, color=CSEP, alpha=0.18, lw=0,
                        label='separation')
        ax.plot(ep, lo, lw=1.2, color=C0, label='lower slot')
        ax.plot(ep, hi, lw=1.2, color=C1, label='upper slot')
        ax.axhline(WINDOW_SLICE, color='k', ls='--', lw=1.1, alpha=0.6,
                   label=f'12.5 ns window (slice {WINDOW_SLICE})')
        ax.axhline(DAS_ANCHOR, color='green', ls=':', lw=1.4, alpha=0.8,
                   label=f'cold-start anchor (slice {DAS_ANCHOR})')

        ax.set_ylabel('committed slice')
        ax.set_ylim(-2, N_SLICES + 1)
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{fp}   latest [{lo[-1]}, {hi[-1]}]  sep {sep[-1]} '
                     f'({sep[-1]*DT:.1f} ns)   median sep {np.median(sep):.0f}   '
                     f'thr {", ".join(f"{t:.1f}" for t in thr[-1])} mV',
                     fontsize=10.5)
        ax.spines['top'].set_visible(False)

        rax = ax.twinx()                      # same axis, read in ns
        rax.set_ylim(-2 * DT, (N_SLICES + 1) * DT)
        rax.set_ylabel('readout time (ns)')

    # Figure-level, not axes-level: an axes legend can only sit INSIDE the plot
    # box (loc=...) or just outside it (bbox_to_anchor), and anything above
    # axes[0] collides with that panel's own set_title. Pinning it to the FIGURE
    # puts it in the band between the suptitle and the first panel, where it
    # covers no data and is read once for all panels.
    handles, labels = axes[0].get_legend_handles_labels()
    # Spacing is reserved in INCHES, not as a figure fraction. The figure grows
    # with the number of seeds (3.4 in per panel), so a fixed fraction reserves
    # a different amount of real space for each campaign: top=0.968 was tuned on
    # a 5-panel figure and printed the legend straight through the first panel's
    # title on a 3-panel one. 0.95 in is what holds all THREE bands: suptitle
    # (0.18 from top), legend (0.50), then the first panel's own set_title.
    h = fig.get_figheight()
    fig.legend(handles, labels, loc='upper center',
               bbox_to_anchor=(0.5, 1 - 0.50 / h),
               fontsize=8, ncol=5, frameon=False)
    axes[-1].set_xlabel('epoch')
    fig.suptitle('ViT_d: which two slices each seed commits to', fontsize=14,
                 y=1 - 0.18 / h)
    plt.tight_layout(rect=[0, 0, 1, 1 - 0.95 / h])
    # after tight_layout, which would otherwise overwrite it
    fig.subplots_adjust(top=1 - 0.95 / h)
    out = os.path.join(HERE, args.out)
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f'saved to {out}')
    for p in logs:
        fp = p.split('ViT_model-')[-1].split('-checkpoints')[0]
        ep, lo, hi, thr = load(p)
        sep = hi - lo
        print(f'  {fp}: {len(ep)} ep, latest [{lo[-1]}, {hi[-1]}], '
              f'sep {sep[-1]} ({sep[-1]*DT:.1f} ns), '
              f'median sep {np.median(sep):.0f}, '
              f'adjacent-ish (<=3) {(sep <= 3).mean()*100:.1f}%')
    for p in dead:
        fp = p.split('ViT_model-')[-1].split('-checkpoints')[0]
        print(f'  {fp}: NaN -- excluded from the plot (router parked, no gradients)')


if __name__ == '__main__':
    main()
