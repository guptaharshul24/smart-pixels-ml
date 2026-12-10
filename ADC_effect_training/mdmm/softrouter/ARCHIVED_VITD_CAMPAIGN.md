# ViT_d campaign (deep head, dropout 0.1, per-epoch delay) — CLOSED 2026-11-11

Directory: `.../shuffled_3d/trained_models_router71_delay_mdmm_vitd`
Superseded by: `..._vitd_perbatch_do02`

Stopped by hand after ~2 days. **Nothing was deleted**: all ~21,000 checkpoints,
every log and the extracted `psi_history.npz` files are kept in place. The
directory is simply no longer written to.

## What ran

Deep `(256,128,64)` head, `PairLatticeRouterLayer`, `custom_loss_v2`
(unclipped), MDMM MinCorr 0.5 on all four targets (scale 1e4, damping 1.0),
Nadam 1e-3, dropout 0.1, quantizer k annealed 1 -> 67 across the full 10,000
epochs, delay LUT refreshed once per epoch, thresholds drawn uniform in
[12, 160] mV. Three concurrent trainers.

## Outcome: 18 seeds, 0 healthy

**15 died at epoch 20** (`AbortOnStuck`), all with non-finite loss from epoch 1.
The cause is the threshold draw and the separation is total:

```
ALIVE   thr_low = 17.7, 22.6, 24.9
DEAD    thr_low = 31.2, 37.4, 38.7, 43.0, 44.0, 44.2, 45.6,
                  53.3, 53.6, 57.9, 66.6, 68.4, 83.9, 104.5, 116.3
```

No overlap. It is **not** LUT coverage: `unvalidated_extrapolation` is 0.35-0.57
in both groups. 31 mV is 534 e- at CvG 0.058, above which the lowest ADC
threshold clears most of the cluster and the input digitizes to near-zero.
The collaborator's band is *wider* (25-160) and costs him nothing, because his
default loss is the CLIPPED v1: the same draw lands on the survivable
val = 99,113 plateau instead of going non-finite.

## The three survivors

```
              epochs   best val          best-epoch pair   final pair
8dd89ac2       7193    -26,963 @ 1426    [69, 70]  87.7%   [66, 70]
6e3319ac       6886    -30,994 @ 4061    [ 7, 70]  15.1%   [ 6,  7]
3ad416e5       6564    -32,552 @ 2151    [ 7, 70]   6.5%   [ 6,  7]
```

`psi_history.npz` (extracted from the checkpoints by `extract_psi_history.py`,
since psi was never logged) shows what `delay_status_log.csv` could not: at
their best epoch, **two of the three were on a WIDE pair**, separation 63 slices
= 12.6 ns, with an anchor at slice 7 and near-indifference to the partner.
That is the collaborator's anchor family. The argmax in the CSV hid it.

For `3ad416e5` the whole arc is visible in `3ad416e5_pairdist_evolution.png`:

```
ep    1 -  83   uniform over all 2,485 pairs
ep  252 - 763   mass piles into the top-right corner against the diagonal
ep      2152    escapes to the anchor-7 band, 6.5% max, 50% mass in 19 pairs
ep      2306    band collapses to its own left edge, [6,7] at 34.8%
ep      6969    100.0% on [6,7]
```

## Why the divergence is NOT (mostly) overfitting

```
3ad416e5      train      val       gap
  ep 2152   -34,201   -31,827     2,374    best
  ep 2300    +3,960    +3,554      -406    both jump +38,000 TOGETHER
  ep 6900   -21,838   +55,577    77,415

6e3319ac
  ep 4062   -34,484   -30,788     3,696    best
  ep 4200    +9,953    +9,569      -384    both jump +44,000 TOGETHER
  ep 6900   -19,257   +91,029   110,286
```

Overfitting does not raise the TRAINING loss by 38,000 in 150 epochs, and the
gap at the blowup epoch is negative. This is the router collapsing onto an
adjacent pair and destroying the information in its own input; both splits feel
it identically. The large gap afterwards is memorization through an
information-free pair. Before the collapse the gap was ~8% of the loss.

`8dd89ac2` IS the textbook case: no joint blowup, train -24,358 -> -36,252 while
val -22,913 -> -17,052, gap 1,445 -> 19,200. It is also the seed that sat on the
adjacent pair [69,70] from epoch ~288, so again: information-poor pair, so the
model memorizes.

## Checkpoints worth keeping if space is ever needed

`3ad416e5` epoch 2152 and `6e3319ac` epoch 4062. Those are genuine anchor-7
wide-pair states and the best evidence that this setup can find the right
answer. `8dd89ac2` epoch 1427 for completeness.

## Known still-open issues, deliberately NOT changed in the successor

Offered and declined for now, recorded so the next campaign's results are read
with them in mind:

- threshold band left at [12, 160], so ~4 in 5 seeds are still expected to die
  at epoch 20
- no smoothing kernel (`smooth_logits` is still `False`)
- quantizer anneal still stretched over the full 10,000 epochs rather than
  pinned to 1,000 then held
- no divergence abort, so a collapsed run still spends its full budget

## Plotting an archived campaign

Every script takes `--campaign`:

    python plot_vitd_losses.py  --campaign trained_models_router71_delay_mdmm_vitd
    python plot_vitd_slices.py  --campaign trained_models_router71_delay_mdmm_vitd
    python plot_pair_lattice.py --campaign trained_models_router71_delay_mdmm_vitd
