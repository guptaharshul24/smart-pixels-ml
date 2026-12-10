# 101-slice no-delay campaign (pre-parity recipe) — CLOSED 2026-12-02

Directory: `.../shuffled_3d/trained_models_router71_delay_mdmm_vitd_nodelay_101sl` (55 GB)
Superseded by: `..._vitd_nodelay_o21parity_101sl`

Stopped by hand at 4,842–7,984 epochs of 10,000. **Nothing deleted.** Closed
because the reference author reviewed the comparison write-up and asked for the
O21.v2a2 settings, which this campaign predates and cannot acquire by resuming:
enabling the smoothing kernel adds a `smooth_sigma` weight these checkpoints do
not contain.

## What ran

101 slices (20.2 ns), no `DelayShiftLayer`, deep `(256,128,64)` head,
`PairLatticeRouterLayer` with **smoothing off**, `custom_loss_v2`, MDMM MinCorr
0.5 on all four targets (scale 1e4, damping 1.0), Nadam 1e-3, dropout 0.1,
quantizer k annealed 1 → 67 across the **full 10,000 epochs**, abort threshold
1e5. Three concurrent trainers, launched 2026-11-29 by the supervisor.

## Outcome: one good checkpoint, two runs in a poor basin

```
            epochs   best val        at ep   final pair    sep
ac0b3f56     7984    -40,793          4279   [10, 100]   18.0 ns
25465482     6730    -28,989          2626   [82, 100]    3.6 ns
657331df     4843    -24,902          1853   [82, 100]    3.6 ns
```

`ac0b3f56` found the right structure: anchor at **slice 10**, matching both our
five-seed 71-slice result and the reference parent's (10, 21). It then went
positive (train +7,701, val +6,472 at ep ~7,850) before partially recovering,
and never beat its epoch-4,279 value.

The other two climbed to [82, 100] with 3.6 ns separation and improved nothing
for 4,100 and 3,000 epochs respectively.

**The checkpoint worth keeping is `ac0b3f56` epoch 4,279 (-40,793).**

## Every partner pinned at slice 100

All three put the late sample on slice 100, the last on the axis, exactly as all
five 71-slice runs pinned at 69/70. That is the cap-degeneracy signature: past
slice 62 the `min(levels, cap)` in `WindowMaxLayer` returns the same digitized
value whichever late slice is chosen, so nothing distinguishes them and the
router drifts to the boundary. The reference has no window cap and its parent
chose slice **21**, i.e. 2.2 ns of separation against our 12–18 ns. Still
untested directly; see `ARCHIVED_VITD_CAMPAIGN.md`.

## Why the recipe was wrong, in the author's words

- k: *"for 10K epochs the k should not be varied from 1 to 67 for the whole
  duration (this will cause the thresholds to vary a lot) ... without this the
  thresholds never settle, as the sigmoids are too smooth compared to the hard
  boundaries."* Measured on this campaign's schedule: k was 2.6 at epoch 1,000
  and 34 at epoch 5,000, so the quantizer was still softening long after the
  routers had committed.
- smoothing: never enabled here; the parent runs the 2-D pair-space kernel at
  σ 4 → 0 over 3,000 epochs.
- abort threshold: 1e5 is the clipped-loss plateau number and is wrong for the
  unbounded v2 loss. The reference uses 1e12 and relies on the non-finite path.

## Plotting it after the fact

```
C=trained_models_router71_delay_mdmm_vitd_nodelay_101sl
python plot_vitd_losses.py  --campaign $C --out nodelay101_losses.png
python plot_vitd_slices.py  --campaign $C --out nodelay101_slices.png --n-slices 101
```
