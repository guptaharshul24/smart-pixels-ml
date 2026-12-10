"""Train/val loss for the ViT_d (deep head) campaign -- all concurrent seeds.

Separate from plot_router71_losses.py for two reasons, both of which would make
a shared script quietly wrong:

  * The campaign directory differs (`_vitd`), and mixing the shallow-head run 1
    into the same figure would invite reading six curves as one family.
  * There is NO likelihood clip floor under loss v2. The old script draws that
    line at 5000*log(1e9) = 103,616, which is a property of the CLIPPED v1 loss:
    a batch pinned at the clip. Under v2 (softplus diag, unclipped) the density
    is never truncated, so no such ceiling exists and drawing one would imply a
    bound that is not there.

Reads training_log.csv directly, so it works mid-run.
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


def load(path):
    # CSVLogger re-writes its header on resume, so the file can hold repeated
    # header rows mid-stream. Drop them rather than crashing.
    rows = [r for r in csv.DictReader(open(path))
            if r.get('epoch') not in (None, '', 'epoch')]
    ep = np.array([int(r['epoch']) for r in rows])
    tr = np.array([float(r['loss']) for r in rows])
    va = np.array([float(r['val_loss']) for r in rows])
    return ep, tr, va


def is_dead(path):
    """A NaN run. NaN is terminal here -- the loss never recovers once the
    density goes non-finite -- so the last recorded val_loss decides it."""
    _, tr, va = load(path)
    return not (np.isfinite(va[-1]) and np.isfinite(tr[-1]))


def split_dead(paths):
    """(alive, dead). Dead runs are kept out of the FIGURE but still reported:
    a flat NaN line carries no information and rescales the axes, while silently
    dropping it would hide that a seed died."""
    alive, dead = [], []
    for p in paths:
        (dead if is_dead(p) else alive).append(p)
    return alive, dead


def fingerprint(path):
    return path.split('ViT_model-')[-1].split('-checkpoints')[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', default='trained_models_router71_delay_mdmm_vitd_perbatch_do02')
    ap.add_argument('--out', default='vitd_losses.png')
    args = ap.parse_args()
    models = os.path.join(BASE, args.campaign)

    logs = sorted(glob.glob(os.path.join(models, '*', '*-checkpoints', 'training_log.csv')))
    logs = [p for p in logs if len(load(p)[0]) > 2]
    logs, dead = split_dead(logs)
    if not logs:
        raise SystemExit(f'no surviving run with data yet under {models} '
                         f'({len(dead)} NaN)')

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    summary = []
    for i, p in enumerate(logs):
        fp = p.split('ViT_model-')[-1].split('-checkpoints')[0]
        ep, tr, va = load(p)
        c = colors[i % 10]
        axes[0].plot(ep, tr, lw=1.3, color=c, label=f'{fp} ({len(ep)} ep)')
        axes[1].plot(ep, va, lw=1.3, color=c,
                     label=f'{fp}  best {va.min():.0f} @ ep {int(ep[va.argmin()])}')
        axes[1].plot(ep[va.argmin()], va.min(), 'o', ms=7, color='k', zorder=5)
        summary.append((fp, len(ep), tr[-1], va[-1], va.min(), int(ep[va.argmin()])))

    axes[0].set_title('Training loss', fontsize=13)
    axes[1].set_title('Validation loss  (loss v2: unclipped, no floor)\n'
                      'symlog: linear within +/-1,000, logarithmic outside',
                      fontsize=12)
    # A diverged v2 run spikes to ~1e8 while the quantity we actually read is a
    # minimum near -3e4. On a linear axis the spike sets the scale and every
    # negative value collapses onto the zero line. symlog keeps BOTH signs and
    # the full range without discarding points, which clipping the y-limits
    # would do silently. linthresh=1e3 keeps the interesting band (-4e4..0)
    # linear so the minima stay readable rather than being compressed by a log
    # that cannot resolve differences near zero.
    axes[1].set_yscale('symlog', linthresh=1e3)
    axes[1].axhline(0, color='0.4', lw=0.9, ls='--', zorder=1)
    for a in axes:
        a.set_xlabel('epoch')
        a.set_ylabel('loss (NLL + MDMM penalty)')
        a.grid(True, alpha=0.3)
        # BELOW the axes, not inside it. The two panels carry DIFFERENT labels
        # (epoch count vs best-val epoch), so one shared figure legend will not
        # serve them, and an in-axes legend sits exactly where the v2 loss puts
        # its upward spikes -- the thing the panel exists to show.
        a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.13),
                 ncol=1, frameon=False)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    # Built from the campaign directory rather than hardcoded: the old fixed
    # string claimed "71-slice ... + in-loop comparator delay" on top of
    # 101-slice no-delay runs.
    c = args.campaign
    bits = ['ViT_d (256,128,64) head']
    bits.append('101 slices' if '101sl' in c else '71 slices')
    bits.append('no delay' if 'nodelay' in c else 'in-loop comparator delay')
    if 'o21parity' in c:
        bits.append('O21.v2a2 parity: smoothing on, k held after 1k ep')
    bits.append('PairLattice router, MDMM')
    fig.suptitle(' | '.join(bits), fontsize=12.5, y=0.985)
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out = os.path.join(HERE, args.out)
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f'saved to {out}')
    for fp, n, tr, va, best, bep in summary:
        print(f'  {fp}: {n} ep, train {tr:.0f}, val {va:.0f}, best val {best:.0f} @ {bep}')
    for p in dead:
        ep, _, _ = load(p)
        print(f'  {fingerprint(p)}: NaN after {len(ep)} ep -- excluded from the plot')


if __name__ == '__main__':
    main()
