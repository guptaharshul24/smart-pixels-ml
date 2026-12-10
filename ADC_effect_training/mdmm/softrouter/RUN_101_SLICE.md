# 101-slice arm: how to build and launch it

The same trainer, orchestrator and plot scripts serve both time axes. One
environment variable picks which.

```
SOFTROUTER_N_SLICES=71    14.2 ns, 8 slices outside the auto-zero window   (default)
SOFTROUTER_N_SLICES=101   20.2 ns, 38 slices outside the window
```

It must be set on **both** the orchestrator and (through it) the trainer,
exactly like `SOFTROUTER_NO_DELAY`. It selects the TFRecord directory, the model's
input shape and the campaign directory together, so those three cannot
disagree; a mismatch would otherwise surface as a shape error deep inside the
first batch.

## Step 1 — build the TFRecords (a few hours, ~18-19 GB)

```
cd ADC_effect_training
nohup /work/users/harshul-cern/smartpixels/pixi-env/.pixi/envs/default/bin/python \
    generate_tfr_101slice_noise_corr_contained.py \
    > generate_tfr_101slice_noise_corr_contained.out 2>&1 &
```

Nothing new is simulated. Each source parquet row already carries
16 x 16 x 101 = 25,856 waveform columns; the 71-slice set took the first 71 and
discarded the rest. The generator is byte-identical to the 71-slice one except
for `N_SLICES` and the output directory, so the two sets differ in exactly one
variable.

It refuses to run if the output directory already holds TFRecords. Check
`query_storage_usage` before starting, not after.

## Step 2 — launch the campaign

```
cd ADC_effect_training/mdmm/softrouter
SOFTROUTER_N_SLICES=101 SOFTROUTER_NO_DELAY=1 nohup \
  /work/users/harshul-cern/smartpixels/pixi-env/.pixi/envs/default/bin/python -u \
  run_orchestrator_softrouter.py > /dev/null 2>&1 &
```

Writes to `trained_models_router71_delay_mdmm_vitd_nodelay_101sl`. A 101-slice
campaign never shares a directory, a journal or a median-threshold file with a
71-slice one: the two search different spaces and a median across both would be
meaningless.

## Step 3 — plots

`plot_vitd_losses.py` needs nothing. `plot_vitd_slices.py` takes `--n-slices`
(the y-axis and the reference lines depend on it). `plot_pair_lattice.py`
figures it out on its own: psi holds one logit per unordered pair, so
C(T,2) = 2,485 means 71 slices and 5,050 means 101.

```
C=trained_models_router71_delay_mdmm_vitd_nodelay_101sl
python plot_vitd_losses.py  --campaign $C --out nodelay101_losses.png
python plot_vitd_slices.py  --campaign $C --out nodelay101_slices.png --n-slices 101
python extract_psi_history.py --campaign $C
python plot_pair_lattice.py --campaign $C
```

## What does NOT change, and why that is the open question

The 12.5 ns auto-zero window still ends at **slice 62**. `N_WINDOW` in
`models/DelayLUT.py` is derived from `WINDOW_NS / DT`, not from the trace
length, so `WindowMaxLayer` keeps taking slices 0-62 whatever the axis length.

The router may still *select* slices beyond it; the window only caps their
digitized level, through `min(levels, cap)`.

**This is why the arm may not teach us anything on its own.** All five
71-slice runs put their partner at slice 69 or 70 out of 70, i.e. hard against
the end of the axis and always outside the window. If that is because slices
past 62 are **degenerate** under the cap (identical digitized output, so no
gradient distinguishes them, so the router drifts to the boundary and stops),
then a 101-slice run will simply park the partner at slice 100 instead, and the
only thing we will have learned is the index of the new boundary.

Settle that first. The test is cheap and runs on a finished checkpoint: feed one
batch, measure the fraction of pixels where the cap binds at the second slot,
and compare the digitized output for slot choices 62, 66, 70. If they are
identical, the degeneracy is real, and the honest result from the 71-slice
campaign is already "anchor at slice 10, partner anywhere past the window"
rather than "[10, 70]".

If the degeneracy is confirmed, the 101-slice arm is only worth running
alongside a decision about what the router is allowed to reach: either restrict
it to the window, or keep the extra slices and accept that the partner index is
set by the axis length rather than by the physics.

## Budget note

Every one of the five 71-slice runs set its best validation loss between epochs
3,688 and 4,814, then overfit for the remaining 5,000 epochs while training loss
kept falling to about -53,000. `EPOCHS` is still 10,000. For the 101-slice arm,
**5,000 is the budget that matters**; halving it halves the wall clock and makes
the repeated session-pod culls far less costly.
