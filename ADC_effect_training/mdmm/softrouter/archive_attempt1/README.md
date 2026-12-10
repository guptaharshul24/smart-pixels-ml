# Attempt 1: 71-slice SoftRouter + in-loop comparator delay — DIVERGED

Stopped by hand at epoch 7,313 of 10,000 on 2026-11-03. The run did not fail,
it converged to a degenerate readout, which is worth keeping as evidence rather
than rerunning blindly.

## What ran

- Data: `TFR_files_71slice_noise_corr_contained`, correlated noise with
  `rho = 0.9332` for adjacent slices, contained clusters.
- Model: `DelayShiftLayer` -> `SimpleRouterLayer(k=2)` -> `SoftQuantizeLayer`
  -> 12.5 ns window cap -> ViT -> MDMM (MinCorr 0.5 on all four targets).
- Delay refreshed every epoch from the live thresholds, `stop_gradient` on `d`.
- Campaign: `run_orchestrator_router71.py`, `secrets.randbits(31)` seeds.

## Outcome

```
seed 16429713 (fp 2abb996a)   NaN by epoch 41    stuck, deleted
seed 83679653 (fp 77c719b8)   7,317 epochs       diverged, archived
campaign healthy runs: 0 of 5
```

Run 0's first attempt under the pre-rename `base_dir` (19 epochs) and the NaN
seed (41 epochs) were deleted; both were two-digit-epoch failures with nothing
to learn from. The 7,317-epoch run is kept at
`trained_models_router71_delay_mdmm/ARCHIVED_DIVERGED_run0_seed83679653_77c719b8`
(13 GB, one checkpoint per epoch — prune to best+last if space is needed).

## What went wrong

**The router collapsed onto an adjacent pair at the end of the window.**

```
4,002 epochs  slices [67, 70]
3,087 epochs  slices [69, 70]
  223 epochs  everything else, all before epoch 800
```

Slices 69 and 70 are 0.2 ns apart on the signal plateau, where the waveform is
flat and, at `rho = 0.933`, the noise is nearly identical between them. That
pair carries almost no timing information and is close to reading the same
sample twice. [67, 70] is 0.6 ns apart and barely better.

**Training loss looked healthy the whole time.** It fell to about -24,800 by
epoch 300 and stayed. Validation bottomed at 1,082 at epoch 28, climbed to
~85,000 within 500 epochs, and sat just below the likelihood clip floor
(103,616) for the remaining 6,800 epochs. The gap opened early and never closed.

The mechanism: `SimpleRouterLayer` SAMPLES a pair each training step but uses the
deterministic top-2 at inference. So the training loss is an average over many
diverse, often informative pairs — the backbone trains as a weight-shared
supernet — while validation always uses the committed degenerate pair. The
collaborator documented the same signature when mu stayed spread.

**The thresholds were the healthy part.** They walked from a random
[12.2, ?, 95.1] start to [10.4, 17.5, 59.5] mV, with the third converging on the
2ns/5ns value of 57.1 mV. So the delay machinery, the per-epoch refresh and the
coupling all worked.

> **CORRECTION (2026-11-06).** This paragraph originally continued: "and LUT
> coverage improved with them (`within_sampled_threshold_band` appeared around
> epoch 2,400 where there had been none)". That is wrong. `DelayRefreshCallback`
> took the CSV header from the status categories present at epoch 0 but each row
> from that epoch's own `sorted(status)`, and the category set shrinks as the
> thresholds move, so values were written under the wrong column names for
> **7,272 of this run's 7,318 rows**. The coverage claim is an artifact of that
> misalignment. Fixed in `models/DelayLUT.py` (`DELAY_STATUSES`, fixed columns,
> zero-filled); see `../RUN1_SHALLOW_HEAD.md`. The epoch, threshold and slice
> columns are unaffected, and the true fractions can be regenerated from the
> logged thresholds with `DelayCurves.refresh`.

## Known gap in the stuck test

`stuck = (not isfinite) or best_val_loss >= ESCAPE_BELOW` with `ESCAPE_BELOW =
5e4`. This run's best was 1,082, so it would have been journalled as **healthy**
and counted toward `TARGET_RUNS`, despite diverging for 7,000 epochs. The NaN
case is caught; a run rescued by one early fluke checkpoint is not. Needs a
divergence test (e.g. best epoch in the first 1% of the budget, or val_loss
trending up over a long window) before the next campaign.

## Candidate fixes for attempt 2

- `anneal_beta=True` on `SimpleRouterLayer`, which sharpens the pair
  distribution; without it nothing pushes it to concentrate.
- `PairLatticeRouterLayer`, built by the collaborator precisely because
  `SimpleRouterLayer`'s rank-1 `p({a,b}) ~ exp(th_a + th_b)` cannot slide a
  preference along time.
- Restrict the router's range so it cannot park on the plateau, or penalise
  pairs whose separation is below some minimum.

## Files here

| file | what |
| --- | --- |
| `training_log.csv` | per-epoch loss and val_loss, 7,317 rows |
| `delay_status_log.csv` | per-epoch thresholds, committed slices, LUT status fractions |
| `soft_quantizer_state_log.csv` | threshold and level trajectory |
| `mdmm_state_log.csv` | constraint penalties and lambdas |
| `router71_delay_runs.jsonl` | campaign journal |
| `orchestrator_router71_clean.log` | orchestrator log, progress bars stripped |
| `router71_losses.png` | the train/val divergence |
