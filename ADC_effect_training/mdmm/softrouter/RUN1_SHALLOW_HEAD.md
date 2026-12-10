# Run 1: 71-slice router + in-loop delay, shallow head — COMPLETE, 10,000 epochs

Seed 83679653, fingerprint `77c719b8`. Finished 2026-11-06 after 2 d 19 h,
roughly 24 s/epoch. This is attempt 2 of the campaign; [attempt 1](archive_attempt1/README.md)
diverged and is archived separately.

Journalled as `completed`, `stuck: false`, best val −24,894.

## What ran

Identical to attempt 1 except for two deliberate changes, both taken from the
collaborator's cold-start campaign:

| | attempt 1 | run 1 (here) |
| --- | --- | --- |
| router | `SimpleRouterLayer` | **`PairLatticeRouterLayer`** |
| loss | `custom_loss` (clipped) | **`custom_loss_v2`** (softplus diag, unclipped) |
| head | `Dense(64)` | `Dense(64)` — unchanged |

Everything else held: `DelayShiftLayer` → router → `SoftQuantizeLayer` → 12.5 ns
window cap → ViT → MDMM (MinCorr 0.5 on all four targets, scale 1e4), Nadam 1e-3,
batch 5,000, 31 steps/epoch, delay curves refreshed each epoch from the live
thresholds with `stop_gradient` on `d`.

## Outcome

**The adjacency trap is solved.** That was the whole point of the two changes
and it worked.

```
median separation      37 slices (7.4 ns)      attempt 1: 0.2-0.6 ns
separation <= 3        12.0% of epochs         attempt 1: ~97%
                       and almost all of those before epoch 800
most-held pair         (32, 70)   4,780 epochs
runner-up              (36, 70)   1,270 epochs
```

**But it overfits from about epoch 4,000.**

```
                 train        val
ep 0-1,000      -19,495     -19,822
ep 3,500-4,500  -28,946     -19,561
ep 6,000-7,000  -29,931     -14,716
ep 9,000-9,999  -30,523     -11,618
final           -30,852     -17,018
```

Best val −24,894 at **epoch 4,087**, pair (34, 70) at that moment. Train keeps
falling for the remaining 6,000 epochs while val drifts up by ~13,000 nats.

**Evaluate epoch 4,087, not the last checkpoint.** This is the opposite of the
collaborator's advice to use `ckpt=last`, which is correct for his chained runs
where a torn val line can freeze the "best" monitor. Ours ran in one process
with an intact log and a smooth minimum, so `best` is real.

## Thresholds

```
start    12.21, 15.94, 95.08 mV      (random draw)
best     10.50, 17.91, 68.47 mV      epoch 4,087
final    10.43, 17.30, 60.43 mV
```

Compare 2ns/5ns Stage 1 at 13.001 / 21.902 / 57.135 mV, and the collaborator's
six mature cold seeds clustering at ~8.5 / 20.3 / 48 mV. Ours sit between the
two on the first and third, lower on the second.

## The delay model was extrapolating almost everywhere

At the final thresholds, 10.43 / 17.30 / 60.43 mV ÷ `CvG` = **180, 298 and
1,042 e⁻**. The LUT's sampled bands are 200-250, 350-400 and 950-1000 e⁻, so
all three ended **outside** every validated band:

```
unvalidated_extrapolation       52.3%
unvalidated_gap_bridge          28.2%
unvalidated_onset_bridge         2.5%   -> ~81% from the fitted continuation
below_continuation_guard        14.4%
below_estimated_onset            2.7%
within_sampled_threshold_band    0.0%   (30.9% at epoch 0)
```

This is not a failure — `extrapolate=True` is set deliberately, because with it
off the delay silently switches itself off for out-of-band thresholds, which
would remove the effect under study. But it does mean the delays this run
trained against are model extrapolation, not measurement, and that is a caveat
on any number taken from it.

## A logging bug found while writing this, now fixed

`DelayRefreshCallback` wrote the CSV header from the status categories present
at epoch 0 (8 of them) but each row from `sorted(status)` **as it stood that
epoch**. The category set shrinks as the thresholds move — 8 at epoch 0, 5 by
the end — so from then on five values were written under the first five header
names. **9,171 of 10,000 rows are misaligned** (attempt 1: 7,272 of 7,318).

Every number is individually correct and attributed to the wrong status, which
is worse than missing data: it reads as a clean trend. The figures above are the
decoded ones.

Fixed in `models/DelayLUT.py`: `DELAY_STATUSES` is now a fixed canonical tuple,
every column written every epoch, absent categories zero-filled, and an
unrecognised category prints a warning instead of vanishing.

**The existing logs are recoverable rather than lost.** The epoch, threshold and
slice columns sit before the status block and are unaffected, and
`DelayCurves.refresh(thr)` is deterministic, so the true status fractions for
any epoch can be regenerated from that epoch's logged thresholds.

### Correction to the attempt-1 README

It states that "LUT coverage improved with them (`within_sampled_threshold_band`
appeared around epoch 2,400 where there had been none)". That reading came from
this misaligned column and does not hold.

## What this says about the next campaign

The router works and the delay coupling works. Two open questions:

1. **The anchor is far from where the collaborator's seeds land.** His six
   mature cold seeds all anchored at slice 10-11 with the partner at 18-23, and
   he measured that moving the anchor 11 → 10 buys ~3° of σα while stretching
   the separation 8 → 13 buys only ~0.5°. Ours anchored at **32**. Whether that
   costs us the same way is for the residual eval to say, not this log.

2. **The overfitting from epoch 4,000 is unexplained.** The deep head is the
   next variable to move, and it is the one remaining difference from his
   winning recipe — along with his smoothing kernel (σ 4 → 0 over 3,000 epochs)
   and his fixed 1,000-epoch anneal horizon, where ours stretches k: 1 → 67
   across all 10,000.

## Files

Run directory (18 GB, **one checkpoint per epoch — prune to best+last**):

```
trained_models_router71_delay_mdmm/
  71slice_router_delay_mdmm_10000ep_ThOf0.0_ThL12.209635298472728_ThH95.0542715671317/
    ViT_model-77c719b8-checkpoints/
```

| file | what |
| --- | --- |
| `training_log.csv` | per-epoch loss and val_loss, 10,000 rows |
| `delay_status_log.csv` | thresholds, committed slices, status fractions (**misaligned, see above**) |
| `soft_quantizer_state_log.csv` | threshold and level trajectory |
| `mdmm_state_log.csv` | constraint penalties and lambdas |
| `checkpoints/` | 10,000 weight files; **epoch 4,087 is the one to evaluate** |

Plots, regenerated at completion: `router71_losses.png`, `router71_slices.png`.
