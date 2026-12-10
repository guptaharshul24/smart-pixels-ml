# Instructions for agents working on this package

These instructions apply to this directory and its descendants. Follow the user's current task; this document supplies implementation context and preservation requirements, not an automatic request to retrain or redesign the model.

## Start here

1. Read `README.md` for setup and API usage, then `README.txt` for the full implementation and limitations.
2. Inspect `spline_network.py`, `network_model.json`, and `validation_summary.json` before changing prediction behavior.
3. Establish the original package baseline using `python verify_package.py` and `python example.py`.

## Task and implementation

- The task is forward prediction: charge and nominal threshold, both in electrons, produce comparator delay in nanoseconds. There is no inverse model or extra acquisition-time input.
- `predict_network` is the public evaluator. It combines a fitted `[2, 4, 1]` cubic B-spline network with onset-aligned low-charge gap continuation, fixed-charge linear gap continuation at higher charge, and opt-in secant continuation beyond threshold coverage.
- The network has 305 parameters and 24 cubic basis functions per edge. It transforms `log(charge / threshold)` and threshold, predicts log-delay, and exponentiates the output.
- The continuation is an imposed assumption, not an additional learned network. Near onset in a gap, it aligns anchor charge coordinates using their first recorded charges, blends delays in ns, then fades the alignment to zero using a cubic smoothstep. Elsewhere the anchors use the same charge. See README.md for the exact formula.
- `predict_linear_continuation` preserves the v1 implementation and its coarse guard for historical comparisons. Normal inference uses `predict_network`.
- `predict_raw_network` / `--raw-network` preserve an earlier, unreliable internal extension for diagnosis. Do not accidentally route normal inference back to it.
- NumPy and SciPy are the only runtime dependencies. Prediction must continue to work without the LUT, training code, plotting libraries, a network connection, or a server.

## Model behavior to preserve

- Keep input/output units explicit. Error metrics in the validation summary are in **picoseconds**; prediction values are in **nanoseconds**.
- Preserve scalar and NumPy-broadcastable inputs, output shapes, support flags and rejection behavior. API rejections are `NaN`; CLI rejections are JSON `null`.
- The sampled threshold bands are 200–250, 350–400 and 950–1000 electrons. A gap greater than 50 electrons between retained columns separates bands in the implementation.
- At a recorded threshold, the charge guard uses its first recorded charge. Between columns, it uses the larger adjacent starting charge.
- In a threshold gap, the estimated start `S` linearly interpolates anchor first recorded charges. From `S` to `B=max(1.5*Tb,Sa,Sb)`, align charge coordinates with the documented smoothstep; at and above `B`, preserve the old fixed-charge rule. Below `S`, decline. The first recorded charge is an availability proxy, not a known physical trigger.
- External threshold continuation still requires charge at least 1.5 times the largest requested or anchor threshold, plus anchor availability. This guard was not relaxed by the v2 onset update.
- External threshold continuation is opt-in. Charge beyond 100,000 electrons is unsupported even when extrapolation is enabled. Nonpositive continuation results are declined, not clipped.
- Retain `unvalidated_onset_bridge`, `below_estimated_onset`, `unvalidated_gap_bridge` and `unvalidated_extrapolation` statuses. A label describing coverage is not a guarantee of accuracy.
- Unless the user's task intentionally changes the fitted model, preserve its coefficients, normalizations, source hash and predictions at source entries.
- Do not impose a universal charge-greater-than-threshold cutoff: the source includes 32 finite entries at charge less than or equal to nominal threshold. Do not turn missing source values into zero delays.
- The source has high-charge upturns and threshold-band crossings. Do not impose global monotonicity merely to make plots look conventional.

## Evidence and known limitations

- Raw network extrapolation oscillated in gaps and collapsed toward zero or grew extremely outside fitted regions. Output-space continuation addressed this numerical mechanism; it did not establish circuit physics.
- The full-data network achieved 9.44 ps RMS fitting error and 335.06 ps maximum fitting error. These are training errors. The continuation preserved all 9,561 original source-point predictions.
- The raw network's original isolated-column test had 43.57 ps RMS over 2,607 points. A later guarded comparison returns 2,605 points and has 30.70 ps RMS. Do not compare those numbers as though they cover identical samples.
- The continuation improved whole-band diagnostics on common returned points. The distant upper-band test still has 92.65 ps RMS and 226.85 ps maximum error, and omits 298 of 2,965 available points. Read the JSON for every fold's exact coverage.
- The v2 onset update adds 572 middle-band holdout points (100.17 ps RMS, 1,029.70 ps maximum). Three points still fall below the estimated start. All 2,684 previously returned values are identical; their 10.50 ps RMS is unchanged. Overall coverage is now 3,256/3,259 with 43.06 ps RMS. Additive and ratio alignment were compared on this same development fold, so it is not a fresh final test.
- `validation_summary.json` retains historical v1 `continued_folds`; use `onset_alignment_update` for the current coverage. The old `continuation_*.png` figures are historical. Current figures are the standalone `delay_continuation_curves.html` and `onset_holdouts.png`.
- Model selection and comparisons reused development splits. They are not fresh independent validation, hardware measurements, or evidence for arbitrary new thresholds.
- The final full-data optimization reached its selected 1,350-iteration budget. Do not describe this as demonstrated convergence or a global optimum.
- No application error tolerance, deployment performance target, or extra operating-condition coverage was established. Do not invent circuit, temperature, supply, process-corner or calibration guarantees.

## Verification and changes

Run from this directory in a Python environment with `requirements.txt` installed:

```bash
python verify_package.py
python example.py
python spline_network.py --charge 5000 --threshold 1200 --extrapolate
```

The last command should produce about `2.0544355788051907` ns and `unvalidated_extrapolation` for the original snapshot. These are software reference outputs, not physical measurements.

- `verify_package.py` checks the manifest first, then 80 current scalar/batch reference cases and 80 preserved v1 cases. Intentional edits to a packaged file therefore cause an integrity mismatch before numerical checks run.
- Keep an original snapshot. Do not regenerate prediction fixtures or alter fitted parameters simply to make a test pass. Separate intended behavior changes from regressions and compare against the original outputs.
- After reviewing intentional file edits, update only the corresponding manifest hashes to identify the changed snapshot, then run the numerical checks. Hash verification is not an authenticity signature or a scientific validation.
- For behavior-preserving changes, keep the original reference predictions and require numerical/status parity. For intended behavior changes, retain the old cases as a comparison and document why outputs or coverage changed before creating a new snapshot.
- Test changed behavior with meaningful boundary, gap, invalid-input, scalar/batch and continuity cases. If comparing accuracy, evaluate both methods on identical points and separately report declined counts and reasons.
- Do not use synthetic prediction sweeps as new training ground truth. Better fitting, prettier plots, or passing software checks do not establish extrapolation accuracy.

## What is and is not included

This handoff contains the evaluator, fitted weights, examples, fixed reference outputs, validation summary and plots. It does **not** contain the original CSV, original per-fold observations, or the complete training/evaluation scripts. The embedded `fit_network` helper alone is not the reproducible experiment pipeline.

If the full source project is available, its relevant files are:

- `AFE_pixB_dspf_Tp27_timewalk_delay.csv`: original observations.
- `analysis/train_spline_network.py`: candidate selection and original network comparisons.
- `analysis/check_continuation.py`: refitted whole-region continuation diagnostics.
- `analysis/check_onset_continuation.py`: v2 coverage/accuracy checks against the cached withheld-region fits; no source-point retraining.
- `analysis/check_spline_network.py`: gradient, guard, continuity and source-preservation checks.
- `analysis/package_model.py`: rebuilds this handoff and ZIP from the canonical evaluator and saved audits.

In that project, edit the canonical `analysis/spline_network.py` before rebuilding; editing only this exported copy would be overwritten by packaging. With only this extracted ZIP, work within its available evidence, and state that retraining or independently repeating LUT accuracy tests requires the original dataset and pipeline.
