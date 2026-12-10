"""Which two time slices the router commits to, epoch by epoch, for the LIVE run.

Reads delay_status_log.csv, which the DelayRefreshCallback writes once per epoch
with the committed readout (`selected_indices()`) alongside the thresholds. One
line per readout slot. The shaded band between them is the separation, which is
the quantity that actually matters: an adjacent pair reads the plateau twice and
carries no timing information, which is how attempt 1 failed.

Only the newest run directory is plotted, deliberately. The archived diverged run
is a different configuration and overlaying it would invite reading the two as a
single trajectory.
"""
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ('/home/harshul-cern/work/projects/SmartPixML/'
          'dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/'
          'shuffled_3d/trained_models_router71_delay_mdmm')
DT = 0.2            # ns per slice
N_SLICES = 71
WINDOW_SLICE = 62   # last slice inside the 12.5 ns auto-zero window

C0, C1, CSEP = "#1f77b4", "#d62728", "#7f7f7f"


def newest_log():
    logs = glob.glob(os.path.join(MODELS, '71slice_router_delay_mdmm_*',
                                  '*-checkpoints', 'delay_status_log.csv'))
    if not logs:
        raise SystemExit('no delay_status_log.csv found')
    return max(logs, key=os.path.getmtime)


def main():
    path = newest_log()
    rows = [r for r in csv.DictReader(open(path))
            if r.get('epoch') not in (None, '', 'epoch')]
    ep = np.array([int(r['epoch']) for r in rows])
    s0 = np.array([int(r['slice0']) for r in rows])
    s1 = np.array([int(r['slice1']) for r in rows])
    lo, hi = np.minimum(s0, s1), np.maximum(s0, s1)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.fill_between(ep, lo, hi, color=CSEP, alpha=0.18, lw=0,
                    label='separation between the two')
    ax.plot(ep, s0, lw=1.2, color=C0, label='slot 0')
    ax.plot(ep, s1, lw=1.2, color=C1, label='slot 1')
    ax.axhline(WINDOW_SLICE, color='k', ls='--', lw=1.2, alpha=0.6,
               label=f'12.5 ns auto-zero window (slice {WINDOW_SLICE})')

    ax.set_xlabel('epoch')
    ax.set_ylabel('committed slice index')
    ax.set_ylim(-2, N_SLICES + 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=10, ncol=2)
    for s in ('top',):
        ax.spines[s].set_visible(False)

    rax = ax.twinx()                      # same axis, read in ns
    rax.set_ylim(-2 * DT, (N_SLICES + 1) * DT)
    rax.set_ylabel('readout time (ns)')

    sep = hi - lo
    fig.suptitle('Router: which two slices it commits to, per epoch', fontsize=15, y=0.97)
    ax.set_title(f'latest [{lo[-1]}, {hi[-1]}]  separation {sep[-1]} slices '
                 f'({sep[-1]*DT:.1f} ns)   |   median separation over the run '
                 f'{np.median(sep):.0f} slices', fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(HERE, 'router71_slices.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f'saved to {out}')
    print(f'  run: {os.path.relpath(path, MODELS)}')
    print(f'  epochs {len(ep)}, latest pair [{lo[-1]}, {hi[-1]}], '
          f'separation {sep[-1]} slices ({sep[-1]*DT:.1f} ns)')
    print(f'  separation: min {sep.min()}, median {np.median(sep):.0f}, max {sep.max()}')
    print(f'  epochs with separation <= 3 (adjacent-ish): '
          f'{(sep <= 3).sum()} of {len(sep)} ({(sep <= 3).mean()*100:.1f}%)')


if __name__ == '__main__':
    main()
