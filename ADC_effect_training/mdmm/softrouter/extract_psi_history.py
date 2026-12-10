"""Pull the router's pair logits psi out of every per-epoch checkpoint.

We never logged psi. `delay_status_log.csv` records only the COMMITTED pair
(the argmax), which is one cell of a 2,485-cell distribution and says nothing
about how much mass sits elsewhere -- a router at 51% on [6,7] and one at 99.9%
on [6,7] log the same two integers. The distribution is recoverable because the
trainer writes one checkpoint per epoch and psi is a model weight.

Reads only the psi dataset from each HDF5 (h5py opens lazily, so this does not
deserialize the backbone), and caches to psi_history.npz so the plotters do not
re-walk thousands of files.

Two things to know about the checkpoint filenames:

  * `weights.<epoch>-t<train>-v<val>.weights.h5` -- the epoch is 1-based here
    and zero-padded to 2, so a lexicographic sort puts epoch 999 after 9999.
    Epochs are parsed, never inferred from sort order.
  * the val field carries a minus sign for negative losses, so the number of
    '-' separators varies. The regex anchors on the leading 'weights.' instead
    of splitting.

Usage:
    python extract_psi_history.py [--campaign DIR] [--force]
"""
import argparse
import glob
import os
import re

import h5py
import numpy as np

BASE = ('/home/harshul-cern/work/projects/SmartPixML/'
        'dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/'
        'shuffled_3d')
PSI_PATH = 'layers/pair_lattice_router_layer/vars/0'
CKPT_RE = re.compile(r'weights\.(\d+)-t')


def epoch_of(path):
    m = CKPT_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def extract_run(ckpt_dir, out_path, force=False):
    """(epochs, psi) for one run, cached at out_path.

    Incremental: an existing cache is extended with whatever epochs appeared
    since, so re-running mid-campaign costs only the new checkpoints.
    """
    files = glob.glob(os.path.join(ckpt_dir, '*.weights.h5'))
    found = {}
    for f in files:
        ep = epoch_of(f)
        if ep is not None:
            found[ep] = f                      # one checkpoint per epoch

    have = {}
    if os.path.exists(out_path) and not force:
        z = np.load(out_path)
        have = dict(zip(z['epochs'].tolist(), z['psi']))

    todo = sorted(set(found) - set(have))
    for i, ep in enumerate(todo):
        try:
            with h5py.File(found[ep], 'r') as h:
                have[ep] = h[PSI_PATH][...].astype(np.float32)
        except (OSError, KeyError) as e:
            # a checkpoint being written right now is a normal mid-run race;
            # skip it and pick it up on the next extraction
            print(f'    skip epoch {ep}: {e}')
        if i and i % 500 == 0:
            print(f'    {i}/{len(todo)}')

    eps = np.array(sorted(have), dtype=np.int32)
    psi = np.stack([have[e] for e in eps]).astype(np.float32)
    np.savez_compressed(out_path, epochs=eps, psi=psi)
    return eps, psi, len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', default='trained_models_router71_delay_mdmm_vitd')
    ap.add_argument('--force', action='store_true',
                    help='re-read every checkpoint instead of extending the cache')
    args = ap.parse_args()

    models = os.path.join(BASE, args.campaign)
    dirs = sorted(glob.glob(os.path.join(models, '*', '*-checkpoints')))
    if not dirs:
        raise SystemExit(f'no run directories under {models}')

    for d in dirs:
        ck = os.path.join(d, 'checkpoints')
        if not os.path.isdir(ck):
            continue
        fp = d.split('ViT_model-')[-1].split('-checkpoints')[0]
        out = os.path.join(d, 'psi_history.npz')
        print(f'{fp}:')
        eps, psi, n_new = extract_run(ck, out, force=args.force)
        print(f'    {len(eps)} epochs ({n_new} newly read), psi {psi.shape} -> {out}')


if __name__ == '__main__':
    main()
