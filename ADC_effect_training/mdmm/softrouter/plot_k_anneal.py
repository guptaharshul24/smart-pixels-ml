"""Quantizer sharpness k and the ADC thresholds, epoch by epoch.

The point of the figure is the collaborator's claim (2026-12-01):

    "for 10K epochs the k should not be varied from 1 to 67 for the whole
     duration (this will cause the thresholds to vary a lot) ... without this
     the thresholds never settle, as the sigmoids are too smooth compared to
     the hard boundaries"

So it plots two campaigns together: one where k was stretched across the whole
10,000-epoch fit, and one where it reaches 67 at epoch 1,000 and is HELD. The
top row is the schedule itself, the bottom row is what the thresholds did under
it, which is the thing the claim is actually about.

Reads soft_quantizer_state_log.csv, written once per epoch by
SoftQuantizeLoggerCallback, so it works mid-run. Runs that NaN'd are dropped:
their k column is non-finite and would blank the axes.

Usage:
    python plot_k_anneal.py                       # the default pair
    python plot_k_anneal.py --campaign A --campaign B --label held --label stretched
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
MIN_ROWS = 100          # anything shorter is a NaN seed that died at epoch 20


def load(path):
    rows = [r for r in csv.DictReader(open(path))
            if r.get('epoch') not in (None, '', 'epoch')]
    ep = np.array([int(r['epoch']) for r in rows])
    k = np.array([float(r['k']) for r in rows])
    thr = np.array([[float(r[f'threshold_{i}']) for i in range(3)] for r in rows])
    good = np.isfinite(k)
    return ep[good], k[good], thr[good]


def runs_of(campaign):
    out = []
    for p in sorted(glob.glob(os.path.join(BASE, campaign, '*', '*-checkpoints',
                                           'soft_quantizer_state_log.csv'))):
        ep, k, thr = load(p)
        if len(ep) >= MIN_ROWS:
            out.append((p.split('ViT_model-')[-1].split('-checkpoints')[0], ep, k, thr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', action='append', default=None)
    ap.add_argument('--label', action='append', default=None)
    ap.add_argument('--out', default='k_anneal.png')
    args = ap.parse_args()

    camps = args.campaign or [
        'trained_models_softrouter_mdmm_vitd_nodelay_o21parity_101sl',
        'trained_models_router71_delay_mdmm_vitd_nodelay_101sl',
    ]
    labels = args.label or (['k held after 1,000 ep (O21.v2a2 parity)',
                             'k stretched over 10,000 ep (superseded)']
                            if args.campaign is None
                            else [c.split('mdmm_')[-1] for c in camps])

    fig, axes = plt.subplots(2, len(camps), figsize=(7.0 * len(camps), 8.4),
                             squeeze=False, sharey='row')
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for col, (camp, lab) in enumerate(zip(camps, labels)):
        rs = runs_of(camp)
        axk, axt = axes[0][col], axes[1][col]
        if not rs:
            for a in (axk, axt):
                a.text(0.5, 0.5, 'no run with data', ha='center', va='center',
                       transform=a.transAxes, color='0.5')
            axk.set_title(lab, fontsize=11)
            continue

        for i, (fp, ep, k, thr) in enumerate(rs):
            c = colors[i % 10]
            axk.plot(ep, k, lw=1.4, color=c, label=f'{fp} ({len(ep)} ep)')
            for j, ls in enumerate(('-', '--', ':')):
                axt.plot(ep, thr[:, j], lw=1.2, color=c, ls=ls,
                         label=f'{fp} thr{j}' if i == 0 else None)

        axk.axhline(67, color='0.4', lw=1.0, ls='--')
        axk.text(0.99, 67, ' k = 67 ', ha='right', va='bottom', fontsize=8,
                 color='0.35', transform=axk.get_yaxis_transform())
        if 'o21parity' in camp:
            for a in (axk, axt):
                a.axvline(1000, color='tab:green', lw=1.2, ls=':')
            axk.text(1000, 4, ' anneal ends, k held', fontsize=8.5,
                     color='tab:green', rotation=90, va='bottom')

        axk.set_title(lab, fontsize=11)
        axk.set_ylabel('quantizer sharpness k')
        axt.set_ylabel('ADC threshold (mV)')
        axt.set_xlabel('epoch')
        for a in (axk, axt):
            a.grid(True, alpha=0.3)
            for sp in ('top', 'right'):
                a.spines[sp].set_visible(False)
        axk.legend(fontsize=8, loc='lower right', frameon=False)
        axt.legend(fontsize=8, loc='upper right', frameon=False, ncol=1,
                   title='solid/dashed/dotted = thr 0/1/2', title_fontsize=8)

    fig.suptitle('Quantizer anneal and what the thresholds did under it',
                 fontsize=13.5, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = os.path.join(HERE, args.out)
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f'saved to {out}')

    for camp, lab in zip(camps, labels):
        print(f'\n{lab}')
        for fp, ep, k, thr in runs_of(camp):
            marks = [e for e in (500, 1000, 2000, 5000) if e <= ep[-1]]
            ks = ', '.join(f'ep {e}: k={k[np.abs(ep - e).argmin()]:.1f}' for e in marks)
            # how much the thresholds moved over the LAST fifth of the run
            tail = thr[int(0.8 * len(thr)):]
            drift = np.ptp(tail, axis=0)
            print(f'  {fp}: {ks}')
            print(f'      final thr {np.round(thr[-1], 2).tolist()} mV, '
                  f'range over last 20% of epochs {np.round(drift, 2).tolist()} mV')


if __name__ == '__main__':
    main()
