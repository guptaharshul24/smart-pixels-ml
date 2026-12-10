"""Training and validation loss for the 71-slice router + in-loop-delay runs.

Reads training_log.csv directly, so it works mid-run. Two panels because the two
curves live on different scales once the run diverges: a shared axis would hide
the training curve entirely.
"""
import csv, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ('/home/harshul-cern/work/projects/SmartPixML/'
          'dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/'
          'shuffled_3d/trained_models_router71_delay_mdmm')
CLIP_FLOOR = 5000 * np.log(1e9)      # whole batch pinned at the likelihood clip


def load(path):
    # CSVLogger appends on resume and re-writes its header, so the file can hold
    # repeated header rows mid-stream. Drop them rather than crashing.
    rows = [r for r in csv.DictReader(open(path))
            if r.get('epoch') not in (None, '', 'epoch')]
    ep = np.array([int(r['epoch']) for r in rows])
    tr = np.array([float(r['loss']) for r in rows])
    va = np.array([float(r['val_loss']) for r in rows])
    return ep, tr, va


def main():
    logs = sorted(glob.glob(os.path.join(MODELS, '*', '*-checkpoints', 'training_log.csv')))
    logs = [p for p in logs if len(load(p)[0]) > 5]
    if not logs:
        raise SystemExit('no training_log.csv with data yet')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for p in logs:
        fp = p.split('ViT_model-')[-1].split('-checkpoints')[0] if 'ViT_model-' in p \
             else p.split('model-')[-1].split('-checkpoints')[0]
        ep, tr, va = load(p)
        axes[0].plot(ep, tr, lw=1.3, label=f'{fp} ({len(ep)} ep)')
        axes[1].plot(ep, va, lw=1.3, label=f'{fp}  best {va.min():.0f} @ ep {int(ep[va.argmin()])}')
        axes[1].plot(ep[va.argmin()], va.min(), 'o', ms=7, color='k', zorder=5)

    axes[0].set_title('Training loss', fontsize=13)
    axes[1].set_title('Validation loss', fontsize=13)
    axes[1].axhline(CLIP_FLOOR, color='tab:red', ls='--', lw=1.4,
                    label=f'likelihood clip floor ({CLIP_FLOOR:.0f})')
    for a in axes:
        a.set_xlabel('epoch'); a.set_ylabel('loss (NLL + MDMM penalty)')
        a.grid(True, alpha=0.3); a.legend(fontsize=8)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    fig.suptitle('71-slice SoftRouter + in-loop comparator delay, MDMM', fontsize=15, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(HERE, 'router71_losses.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f'saved to {out}')
    for p in logs:
        ep, tr, va = load(p)
        print(f'  {os.path.basename(os.path.dirname(p))}: {len(ep)} ep, '
              f'train {tr[-1]:.0f}, val {va[-1]:.0f}, best val {va.min():.0f} @ {int(ep[va.argmin()])}')


if __name__ == '__main__':
    main()
