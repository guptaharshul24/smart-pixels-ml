# Delay + SoftTimeRouter training plan

Parked 2026-10-14 to pick up after a detour. Everything below was read and, where
it says "measured", actually run, not inferred. Companion to `delay_plan.md`,
which covers the finished pass-through study.

**Goal of the next phase.** The pass-through showed re-timing rescues position but
not angle. The SoftTimeRouter learns the two readout slices jointly with the
thresholds, so the question becomes whether a learned readout can do better than a
global shift under per-pixel time-walk.

---

## 1. Inputs now in hand

| Thing | Where | What it is |
|---|---|---|
| Router branch | `arghya/softtimerouter` (github.com/ArghyaRanjanDas/smart-pixels-ml), head `8169442` | 5 router variants + campaigns O21-O24 |
| New LUT | `delays/AFE_pixB_dspf_Tp27_timewalk_delay.csv` | 315 Q rows x 33 Qth cols, 5 e- steps |
| Fitted delay model | `delays/LUT_interpolation/delay_continuation_model.zip` | continuous `d(Q, T)`, no LUT needed at inference |

---

## 2. The router branch, and what it already settled

Five first-layer variants, all siblings of `SoftQuantizeLayer`, all offline tools:
only the chosen indices and thresholds cross to the ASIC. Model is
`Input(16,16,101) -> Router -> SoftQuantize -> backbone`, both annealed jointly,
thresholds starting random (they are slice-dependent, so seeding them from the
known optimum would bias the router).

- `SoftRouterLayer` — 2 slots, masked softmax over 101 slices, cosine anneal
  k: 1 -> 67, SoftQuantize-style STE. Duplicate-free by construction, no penalty.
- `SimpleRouterLayer` — exact pair sampling, `p({a,b}) ~ exp(th_a + th_b)`,
  closed-form marginals, `Cov(z) @ dz` custom gradient. No annealer, no STE.
- `PairLatticeRouterLayer` — free logit per pair, Gaussian-blurred in pair space.
  Used by O22/O24.
- `TwoRouterLayer` — independent slot routers, so "one early + one late" is the
  default expressive mode rather than a contortion of one softmax.
- `UCBRouterLayer` — discounted-UCB bandit over the 5,050 pairs, gradient-free.

**Findings that matter more than the mechanism:**

- Routers go **late**. Option D hit slice 78 in 6/6 seeds (pairs 73-89). Best seed
  sx 6.19 um, sy 1.72 um, but **angles still collapse** (cot pulls 1.37).
- Timing autopsy (`docs/figs/fig_timing_autopsy.png`): analog timing SNR peaks ~5
  at slice ~25 and is <1 past ~slice 60. The hand-picked `[11,26]` was the
  analog-timing optimum. 200 ps shaping erodes timing 3x and the 2-bit ADC crushes
  the few-percent shape differences, so a router optimizing post-quantization NLL
  rationally abandons timing for amplitude.
- Adding a bias/MDMM constraint flips it the other way: O24/O24b migrated to the
  anchor-8 family (8,19)-(8,22) with thresholds pulled **down 30-40%**, which
  removes bias but costs sx +34-46%, sy +65-106%. Four cold seeds, 10,000 epochs.
- Branch verdict: no arm dominates; ship a recovered O22 checkpoint.

**So the branch already established, with no delay anywhere, that this readout
trades position against angle and no router setting fixes both.**

Generator traps recorded on the branch, which apply to any TFR we build:
`max_workers=1` (per-file row counts are collected in completion order, silently
truncating tails), pin `labels_scale` explicitly (train/test scales differ),
dropna in the prefilter (batch plan counts rows before its own dropna).

---

## 3. The new LUT

33 threshold columns at **5 e- steps** in three bands, **200-250, 350-400,
950-1000 e-**, against 315 charge rows. That is 5x finer than the old 25 e- grid,
and the bands are centred on our thresholds:

```
13.001228 mV -> 224.2 e-      21.901985 mV -> 377.6 e-      57.135010 mV -> 985.1 e-
```

The column-snapping caveat we carried through the pass-through is gone; 985.1 lands
0.1 e- from a tabulated column. The old column-975 hole problem is moot.

---

## 4. The fitted continuation model

Forward model, charge + nominal threshold (both e-) -> delay (ns) + status. Needs
only numpy and scipy; the LUT is not required at inference.

- Cubic B-spline network `[2,4,1]`, 305 parameters, 24 basis functions per edge.
  Each edge is `phi(x) = a*x + sum_k c_k B_k(x)`. Inputs are normalized
  `log(Q/T)` and `T`; output is log-delay, exponentiated. KAN-style, not PyKAN.
- Fitted with delay-weighted squared log-error, second-difference penalty 1e-7,
  seed 23, 1,350 iterations chosen on validation columns. Budget was reached;
  convergence was **not** established.
- Gaps and out-of-range thresholds use **explicit continuation rules, not the
  network** — the raw network oscillated in gaps and its tails collapsed or
  exploded. Linear interpolation of final delays at fixed charge, plus a v2
  onset-alignment smoothstep near curve starts. Opt-in secant beyond the bands.
- Every prediction carries a status; declines return NaN rather than a guess.
- CSV delays are read as **seconds** and converted to ns, same convention as our
  `lut_loader.py`.

Fit error 9.44 ps RMS overall (2.75 ps bulk, 41.6 ps near onset), 335 ps max.
Withheld-region evidence, raw vs continued on identical returned points:

```
region removed        returned/total   raw RMS   continued RMS
middle 350-400          2684/3259      422.6 ps       10.5 ps
upper edge 980-1000     1207/1344      541.5 ps        6.5 ps
upper band 950-1000     2667/2965      318.2 ps       92.7 ps
```

These are reused development folds, not independent validation. No application
error budget was ever specified.

**Verified here (2026-10-14):** `verify_package.py` passes on the project pixi env
(python 3.12.13, numpy 2.4.6, scipy 1.18.0). No separate environment needed.

### Measured coverage on our own validation set

526,122 fired pixels, our MDMM thresholds, `extrapolate=False`:

```
within_sampled_threshold_band   368,744   70.09%
near_onset_prediction           131,353   24.97%
below_charge_guard               26,025    4.95%   declined, NaN
```

No gap or extrapolation statuses at all — the LUT was built for our thresholds.
Delays on the returned 95%: min 1.653, median 3.303, mean 4.378, max 15.544 ns,
against 1.694 / 3.117 / 4.353 / 15.867 from the old table.

### The coverage trap, measured

Converting threshold sets through `CvG = 0.058`:

```
ours (MDMM, live)   13.0 / 21.9 / 57.1 mV ->  224 / 378 / 985 e-   all INSIDE the bands
O24b inherited       8.6 / 20.2 / 47.5 mV ->  148 / 349 / 819 e-   two outside
O24 cold learned     5.3 / 15.6 / 38.9 mV ->   91 / 269 / 671 e-   two outside, one below all
```

Probed directly: at our thresholds every prediction is `within_sampled_threshold_band`
or `near_onset_prediction`. At the router's freely learned thresholds **every**
prediction came back `unvalidated_extrapolation`, `unvalidated_gap_bridge` or
`unvalidated_onset_bridge`.

**This is the binding constraint on joint training.** A freely learned threshold
leaves LUT coverage, and its delay becomes an unvalidated extrapolation feeding
every training step.

### Declines, and what to do with them

The model declines 4.95% of fired pixels (`below_charge_guard`, Q_in 226-398 e-,
median 245) where the **old LUT clamped them to its first row, 15.867 ns** — the
clamp artifact we already knew was unphysical. It refuses to invent a number.

Resolution, and it is defensible rather than arbitrary: **declined means the
crossing does not register inside the 12.5 ns window**, so floor the pixel to the
level below. That is what the old clamp produced anyway, since 15.867 ns exceeded
the window and those pixels were capped regardless. The fractions agree: 4.95%
declined now against 5.28% past the window before.

---

## 5. Plan

**Step 0 — threshold policy.** Decide before anything else. Either constrain the
learned thresholds to the sampled bands (box penalty or reparameterisation), or
let them roam and carry the status flags through to the report, declining what the
model declines. Recommend constraining: an unvalidated delay feeding every
training step is not something that can be caveated afterwards.
Sub-item: adopt the decline rule above (declined -> floored by the window).

**Step 1 — delayed all-101 TFRs.** Apply the delay to the *waveform*, not the
sampling:

```
w_delayed[i] = w[i - round(d / 0.2)]        d = predict_network(Q_in, T_kmax)
```

The router then sees an already-delayed trace and needs no gradient through the
LUT. Build a no-delay all-101 control from the same parquets so the two differ in
exactly one variable. Mind the generator traps in section 2. Note the all-101 set
on the branch (`TFR_files_all101_noise_contained_discovery`) is in the project dir
and **not readable by us**, so this generates our own.

**Step 2 — window cap in-graph.** On a pre-delayed waveform a crossing happens at
`t_k + d_k`, which is exactly what the 12.5 ns window tests. So

```
level = min( digitize(routed sample), digitize(max over slices <= 12.5 ns) )
```

It uses the learned thresholds automatically, needs no side channel, and lets the
stored data stay in mV instead of levels.

**Step 3 — run two arms, not five.** `PairLattice` (what O22/O24 ran) and
`SimpleRouter` (the clean comparison). No-delay baselines already exist for both.

**Step 4 — the measurement.** Where does the router put the pair relative to its
no-delay choice? Median delay 3.3 ns ~ 16 slices, so pure compensation predicts the
same pair shifted ~16 slices later.

### Prediction, recorded before running

The delay spread is 1.65 to 15.5 ns, about 70 slices, and it is **per pixel**. A
2-slice global readout cannot re-align per-pixel timing, so no choice of pair can
undo it. The pass-through already showed this shape: position recovered to 0.96
with a global shift, angles stalled near 0.6. If the router confirms it, the
conclusion is not "we picked the wrong slices" but **k=2 is insufficient under
time-walk**, which is a far more useful statement for the ASIC discussion than
another threshold tune.

---

## 6. Numbers worth not re-deriving

Pass-through results, frozen Stage 2 (`64d9b19b`) and Stage 2.5 (`e61b24cc`)
no-noise weights, correlations:

```
                                     x       y    cotA    cotB
Stage 2   baseline (no delay)    0.975   0.974   0.991   0.978
Stage 2   delay, readout 2/5 ns  0.864   0.813  -0.379  -0.386
Stage 2   delay, +1.6 ns (min)   0.950   0.929   0.704   0.366
Stage 2   delay, +3.2 ns (med)   0.960   0.960   0.608   0.626
Stage 2.5 baseline (no delay)    0.967   0.969   0.982   0.968
Stage 2.5 delay, readout 2/5 ns  0.851   0.820  -0.331  -0.404
Stage 2.5 delay, +1.6 ns (min)   0.923   0.926   0.567   0.327
Stage 2.5 delay, +3.2 ns (med)   0.951   0.957   0.541   0.629
```

Negative angle correlations at the original sampling are the anti-correlated
collapse mode, which residual width alone cannot distinguish — the reason every
eval emits predicted-vs-true distribution plots.
