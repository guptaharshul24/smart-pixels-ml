"""The router's full pair distribution p(i,j) as a lower-triangular 2D map.

`delay_status_log.csv` records only the argmax pair, which is one cell out of
C(71,2) = 2,485 and cannot distinguish a router at 51% on [6,7] from one at
99.9% on [6,7]. Both log the same two integers. This plots the whole
distribution, read from the per-epoch checkpoints by extract_psi_history.py.

Orientation. The matrix holds a cell only for i < j (a pair is unordered, and
`np.triu_indices(T, k=1)` is how the layer enumerates them). Plotted with the
LATER slice j on x and the EARLIER slice i on y, both increasing, origin at
bottom left, every occupied cell satisfies x > y and the populated triangle
sits at the BOTTOM RIGHT. The diagonal is the degenerate "same slice twice"
limit, so proximity to it is exactly the adjacency trap: mass hugging the
diagonal is a router reading one sample twice.

  sigma = 0 throughout this campaign (smooth_logits was never enabled), so
  p = softmax(psi) with no kernel in between. If smoothing is ever turned on,
  this script must blur psi before the softmax to show what the layer samples.

Three outputs per run:
  <fp>_pairdist_best.png    the best-val epoch alone, large
  <fp>_pairdist_evolution.png  a snapshot grid: epoch 1, log-spaced, best, last
  <fp>_pairdist.gif         the whole trajectory (skip with --no-gif)

Usage:
    python plot_pair_lattice.py [--campaign DIR] [--frames N] [--no-gif]
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib import animation

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = ('/home/harshul-cern/work/projects/SmartPixML/'
        'dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/'
        'shuffled_3d')
N_SLICES = 71
DT = 0.2             # ns per slice
WINDOW_SLICE = 62    # last slice inside the 12.5 ns auto-zero window
DAS_ANCHOR = 10      # the collaborator's converged anchor
# Fixed across every panel and every run. A per-panel autoscale would make a
# diffuse early epoch and a collapsed late one look equally bright, which is
# the one comparison these figures exist to make.
VMIN, VMAX = 1e-6, 1.0
IA, IB = np.triu_indices(N_SLICES, k=1)
UNIFORM = 1.0 / len(IA)


def set_n_slices(t):
    """Rebind the pair index tables for a different time axis.

    psi has length C(T,2), so T is recoverable from a run's own psi_history and
    never has to be supplied: 2,485 for 71 slices, 5,050 for 101."""
    global N_SLICES, IA, IB, UNIFORM
    N_SLICES = int(t)
    IA, IB = np.triu_indices(N_SLICES, k=1)
    UNIFORM = 1.0 / len(IA)


def pair_matrix(psi_row):
    """(T,T) of p(i,j) for i<j, NaN elsewhere, from one epoch's psi."""
    p = np.exp(psi_row - psi_row.max())
    p /= p.sum()
    m = np.full((N_SLICES, N_SLICES), np.nan, dtype=np.float64)
    m[IA, IB] = p                       # row = earlier slice i, col = later j
    return m, p


def summarize(p):
    """(argmax pair, its mass, entropy in nats, #pairs holding 50% of the mass)."""
    s = int(np.argmax(p))
    order = np.sort(p)[::-1]
    n50 = int(np.searchsorted(np.cumsum(order), 0.5) + 1)
    ent = float(-(p * np.log(p + 1e-30)).sum())
    return (int(IA[s]), int(IB[s])), float(p[s]), ent, n50


def load_val(run_dir):
    """(epochs, val_loss) from training_log.csv, or (None, None)."""
    path = os.path.join(run_dir, 'training_log.csv')
    if not os.path.exists(path):
        return None, None
    rows = [r for r in csv.DictReader(open(path))
            if r.get('epoch') not in (None, '', 'epoch')]
    if not rows:
        return None, None
    ep = np.array([int(r['epoch']) + 1 for r in rows])   # checkpoints are 1-based
    va = np.array([float(r['val_loss']) for r in rows])
    return ep, va


def draw(ax, m, p, epoch, val=None, cbar=False, fig=None, labels=True):
    im = ax.imshow(m, origin='lower', cmap='magma',
                   norm=LogNorm(vmin=VMIN, vmax=VMAX),
                   extent=(-0.5, N_SLICES - 0.5, -0.5, N_SLICES - 0.5),
                   interpolation='nearest', aspect='equal')
    ax.plot([-0.5, N_SLICES - 0.5], [-0.5, N_SLICES - 0.5],
            color='0.45', lw=0.8, ls='--')        # i == j, the degenerate limit
    ax.axvline(WINDOW_SLICE, color='cyan', lw=0.8, alpha=0.65)
    ax.axhline(DAS_ANCHOR, color='lime', lw=0.8, alpha=0.65)

    (a, b), pmax, ent, n50 = summarize(p)
    # kept as a handle rather than fished out of ax.lines: ArtistList is
    # immutable in matplotlib >= 3.7, and the animation has to move this marker
    marker, = ax.plot(b, a, marker='o', ms=7, mfc='none', mec='white', mew=1.4)
    ttl = f'ep {epoch}   [{a}, {b}]  {pmax*100:.1f}%'
    if val is not None and np.isfinite(val):
        ttl += f'   val {val:,.0f}'
    ax.set_title(ttl, fontsize=9)
    if labels:
        ax.set_xlabel('later slice j')
        ax.set_ylabel('earlier slice i')
    ax.set_xlim(-0.5, N_SLICES - 0.5)
    ax.set_ylim(-0.5, N_SLICES - 0.5)
    if cbar and fig is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label('p(pair)')
        cb.ax.axhline(UNIFORM, color='white', lw=1.2)
    return im, marker, (a, b), pmax, ent, n50


def snapshot_epochs(eps, best_ep, n=11):
    """Epoch 1, log-spaced through the run, the best epoch, and the last."""
    lo, hi = int(eps[0]), int(eps[-1])
    grid = np.unique(np.round(np.logspace(np.log10(max(lo, 1)),
                                          np.log10(hi), n - 2)).astype(int))
    want = sorted(set(grid.tolist()) | {lo, hi} | ({best_ep} if best_ep else set()))
    # snap each request onto an epoch that actually has a checkpoint
    return sorted({int(eps[np.abs(eps - w).argmin()]) for w in want})


def do_run(run_dir, fp, frames, make_gif):
    z = np.load(os.path.join(run_dir, 'psi_history.npz'))
    eps, psi = z['epochs'], z['psi']
    # Derive the time axis from psi itself rather than asking for it: psi holds
    # one logit per unordered pair, so C(T,2) == psi.shape[1] pins T exactly.
    n_pairs = psi.shape[1]
    t = int(round((1 + np.sqrt(1 + 8 * n_pairs)) / 2))
    if t * (t - 1) // 2 != n_pairs:
        raise SystemExit(f'{fp}: psi has {n_pairs} entries, which is not C(T,2) for any T')
    if t != N_SLICES:
        set_n_slices(t)
    vep, val = load_val(run_dir)
    vmap = dict(zip(vep.tolist(), val.tolist())) if vep is not None else {}
    best_ep = int(vep[np.nanargmin(val)]) if vep is not None else int(eps[-1])

    # ---- best epoch, alone -------------------------------------------------
    k = int(np.abs(eps - best_ep).argmin())
    m, p = pair_matrix(psi[k])
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    _, _, (a, b), pmax, ent, n50 = draw(ax, m, p, int(eps[k]),
                                        vmap.get(int(eps[k])), cbar=True, fig=fig)
    ax.set_title(f'{fp}  best val epoch {int(eps[k])}\n'
                 f'committed [{a}, {b}]  sep {b-a} ({(b-a)*DT:.1f} ns)  '
                 f'mass {pmax*100:.1f}%  entropy {ent:.2f} nats  '
                 f'50% in {n50} pair(s)', fontsize=10.5)
    out_best = os.path.join(HERE, f'{fp}_pairdist_best.png')
    fig.tight_layout(); fig.savefig(out_best, dpi=150); plt.close(fig)

    # ---- evolution grid ----------------------------------------------------
    snaps = snapshot_epochs(eps, best_ep)
    ncol = 4
    nrow = int(np.ceil(len(snaps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.6 * nrow),
                             squeeze=False)
    im = None
    for ax, e in zip(axes.ravel(), snaps):
        j = int(np.abs(eps - e).argmin())
        mm, pp = pair_matrix(psi[j])
        im, _, _, _, _, _ = draw(ax, mm, pp, int(eps[j]), vmap.get(int(eps[j])),
                                 labels=False)
        if e == best_ep:
            for s in ax.spines.values():
                s.set_color('tab:green'); s.set_linewidth(2.2)
    for ax in axes.ravel()[len(snaps):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('later slice j')
    for ax in axes[:, 0]:
        ax.set_ylabel('earlier slice i')
    fig.suptitle(f'{fp}: router pair distribution p(i, j) through training   '
                 f'(green border = best val epoch; dashed = i==j; '
                 f'cyan = 12.5 ns window; green = anchor {DAS_ANCHOR})',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 0.93, 0.96])
    cax = fig.add_axes([0.945, 0.12, 0.013, 0.76])
    cb = fig.colorbar(im, cax=cax); cb.set_label('p(pair)')
    cb.ax.axhline(UNIFORM, color='white', lw=1.2)
    out_evo = os.path.join(HERE, f'{fp}_pairdist_evolution.png')
    fig.savefig(out_evo, dpi=140); plt.close(fig)

    out_gif = None
    if make_gif:
        idx = np.unique(np.linspace(0, len(eps) - 1, min(frames, len(eps))).astype(int))
        fig, ax = plt.subplots(figsize=(7.0, 6.2))
        mm, pp = pair_matrix(psi[idx[0]])
        im, marker, *_ = draw(ax, mm, pp, int(eps[idx[0]]),
                              vmap.get(int(eps[idx[0]])), cbar=True, fig=fig)

        def update(f):
            mm, pp = pair_matrix(psi[f])
            im.set_data(mm)
            (a, b), pmax, _, _ = summarize(pp)
            v = vmap.get(int(eps[f]))
            marker.set_data([b], [a])
            ax.set_title(f'{fp}   ep {int(eps[f])}   [{a}, {b}]  {pmax*100:.1f}%'
                         + (f'   val {v:,.0f}' if v is not None and np.isfinite(v) else ''),
                         fontsize=10)
            return [im]

        anim = animation.FuncAnimation(fig, update, frames=idx, interval=90, blit=False)
        out_gif = os.path.join(HERE, f'{fp}_pairdist.gif')
        anim.save(out_gif, writer=animation.PillowWriter(fps=11))
        plt.close(fig)

    return out_best, out_evo, out_gif, (int(eps[k]), a, b, pmax, ent, n50, len(eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', default='trained_models_router71_delay_mdmm_vitd_perbatch_do02')
    ap.add_argument('--frames', type=int, default=160)
    ap.add_argument('--no-gif', action='store_true')
    ap.add_argument('--min-epochs', type=int, default=100,
                    help='skip runs shorter than this (the NaN seeds die at 20)')
    args = ap.parse_args()

    models = os.path.join(BASE, args.campaign)
    runs = sorted(glob.glob(os.path.join(models, '*', '*-checkpoints',
                                         'psi_history.npz')))
    if not runs:
        raise SystemExit(f'no psi_history.npz under {models} '
                         f'-- run extract_psi_history.py first')

    for npz in runs:
        run_dir = os.path.dirname(npz)
        fp = run_dir.split('ViT_model-')[-1].split('-checkpoints')[0]
        n = len(np.load(npz)['epochs'])
        if n < args.min_epochs:
            print(f'{fp}: {n} epochs -- skipped (NaN seed)')
            continue
        b, e, g, (bep, a, bb, pmax, ent, n50, ne) = do_run(
            run_dir, fp, args.frames, not args.no_gif)
        print(f'{fp}: {ne} epochs')
        print(f'    best epoch {bep}: [{a}, {bb}] sep {bb-a} ({(bb-a)*DT:.1f} ns), '
              f'mass {pmax*100:.1f}%, entropy {ent:.2f} nats, 50% in {n50} pair(s)')
        print(f'    {b}')
        print(f'    {e}')
        if g:
            print(f'    {g}')


if __name__ == '__main__':
    main()
