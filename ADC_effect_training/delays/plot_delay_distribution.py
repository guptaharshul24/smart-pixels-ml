"""Per-pixel delay distribution over the val set, raw LUT values vs 200 ps bins.

The two panels are the same 526k delays, differing only in whether the LUT value
is shown as tabulated or as the pipeline actually quantises it. The MPV moves
between them, and the point of the figure is to show why.

Raw, the LUT is sparse near threshold (consecutive rows ~1.4 ns apart at
Qin 250-300 e-) and dense in the bulk (~0.02 ns apart at 850-900 e-). So the
near-threshold clamp row stands alone as the tallest single value, while the bulk
is spread thin across many tabulated values that are physically indistinguishable
at 200 ps. Binning pools the bulk and leaves the clamp row alone, so the MPV jumps
from the clamp to the bulk. No pixel moves; only the pooling changes.

Delays are d_kmax, one per pixel from the LUT column of its highest reached
threshold, over the same parquet segments the val TFRs were built from, restricted
to fired pixels (d > 0).

Usage:
  python plot_delay_distribution.py
  python plot_delay_distribution.py --cache /path/to/delays.npy
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lut_loader as L                                                   # noqa: E402
from run_delay_study import DT, THRESHOLDS_MV, WINDOW, CvG               # noqa: E402


def compute_delays():
    from generate_tfr_delay_val import (SRC_TFR, PARQUET_DIR, load_parquet,
                                        pixel_delay_and_cap)
    cols, points = L.build(THRESHOLDS_MV)
    meta = json.load(open(os.path.join(SRC_TFR, 'metadata.json')))
    files = sorted(glob.glob(os.path.join(PARQUET_DIR, 'part.*.parquet')))
    cache_idx, cache_w, out = None, None, []
    for bm in meta['batch_metadata']:
        chunks = []
        for seg in bm['segments']:
            if seg['file_idx'] != cache_idx:
                cache_w = load_parquet(files[seg['file_idx']])
                cache_idx = seg['file_idx']
            chunks.append(cache_w[seg['row_start']:seg['row_end'] + 1])
        w = np.concatenate(chunks, axis=0)
        d, _ = pixel_delay_and_cap(w, points)
        out.append(d[d > 0].astype(np.float64))
        del w, chunks
    return np.concatenate(out), cols


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', default=os.path.join(HERE, 'delay_values_val.npy'),
                   help='npy to read the per-pixel delays from, or write them to')
    p.add_argument('--out', default=os.path.join(HERE, 'delay_distribution.png'))
    args = p.parse_args()

    if os.path.exists(args.cache):
        d = np.load(args.cache)
        cols = L.build(THRESHOLDS_MV)[0]
        print(f'loaded {d.size:,} delays from {args.cache}')
    else:
        d, cols = compute_delays()
        np.save(args.cache, d)
        print(f'computed {d.size:,} delays, cached to {args.cache}')

    N = d.size
    raw = Counter(np.round(d, 6))
    rv = np.array(sorted(raw))
    rc = np.array([raw[v] for v in rv])
    mpv_raw, n_raw = rv[rc.argmax()], rc.max()

    binned = np.round(np.round(d / DT) * DT, 6)
    bn = Counter(binned)
    bv = np.array(sorted(bn))
    bc = np.array([bn[v] for v in bv])
    mpv_bin, n_bin = bv[bc.argmax()], bc.max()

    med, mn = np.median(d), d.min()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    for ax, (v, c, mpv, nm, title, note) in zip(axes, [
        (rv, rc, mpv_raw, n_raw, f'Raw LUT values ({len(rv)} distinct)',
         'sparse near threshold, dense in the bulk'),
        (bv, bc, mpv_bin, n_bin, f'Rounded to 200 ps ({len(bv)} bins)',
         'the precision the pipeline actually uses'),
    ]):
        wid = 0.03 if v is rv else DT * 0.9
        ax.bar(v, c / N * 100, width=wid, color='tab:blue', alpha=0.8,
               align='center', edgecolor='none')
        # Mark the MPV on the bar itself rather than with a full-height line, so it
        # does not read as taller than the bulk it is being compared against.
        ax.plot([mpv], [nm / N * 100], marker='v', color='tab:red', ms=9, zorder=5)
        ax.annotate(f'MPV {mpv:.3f} ns\n{nm:,} px ({nm / N * 100:.2f}%)',
                    xy=(mpv, nm / N * 100), xytext=(0.40, 0.93),
                    textcoords='axes fraction', color='tab:red', fontsize=9,
                    ha='left', va='top',
                    arrowprops=dict(arrowstyle='->', color='tab:red', lw=1.3))
        ax.axvline(med, color='tab:green', lw=1.2, ls='--',
                   label=f'median {med:.3f} ns')
        ax.axvline(mn, color='tab:purple', lw=1.2, ls=':', label=f'min {mn:.3f} ns')
        ax.axvline(WINDOW, color='0.35', lw=1.2, ls='-.',
                   label=f'{WINDOW} ns auto-zero window')
        ax.set_title(f'{title}\n{note}', fontsize=10)
        ax.set_xlabel('per-pixel delay $d_{k_{max}}$ (ns)')
        ax.set_yscale('log')
        ax.set_xlim(1.2, 16.6)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='lower left', framealpha=0.9)

    axes[0].set_ylabel('fired pixels (% per value / per bin)')
    fig.suptitle(
        f'Comparator delay distribution, val set  |  {N:,} fired pixels  |  '
        f'LUT columns {cols} e$^-$\n'
        f'MPV {mpv_raw:.3f} ns raw -> {mpv_bin:.3f} ns at 200 ps: no pixel moves, '
        f'binning pools the dense bulk and leaves the near-threshold clamp row alone',
        fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(args.out, dpi=140, bbox_inches='tight')
    print(f'saved to {args.out}')

    print(f'\n{"":<22}{"MPV":>10}{"px":>12}{"%":>8}')
    print(f'{"raw LUT values":<22}{mpv_raw:10.3f}{n_raw:12,}{n_raw / N * 100:8.2f}')
    print(f'{"200 ps bins":<22}{mpv_bin:10.3f}{n_bin:12,}{n_bin / N * 100:8.2f}')
    print(f'\nmin {mn:.3f}  median {med:.3f}  mean {d.mean():.3f}  max {d.max():.3f} ns')
    print(f'past the {WINDOW} ns window: {(d > WINDOW).sum():,} px '
          f'({(d > WINDOW).mean() * 100:.2f}%)')


if __name__ == '__main__':
    main()
