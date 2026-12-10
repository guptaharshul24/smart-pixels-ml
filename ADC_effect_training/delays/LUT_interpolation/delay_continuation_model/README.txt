DELAY APPROXIMATOR: B-SPLINE NETWORK WITH ONSET-ALIGNED DELAY CONTINUATION
Snapshot v2, 12 October 2026

Start with README.md for the quick overview. Coding agents should also read
AGENTS.md for implementation context, preservation requirements and checks.

This package evaluates a fitted forward model without the original LUT or any
retraining. Input: charge and nominal threshold, both in electrons. Output:
comparator delay in nanoseconds plus a status describing support or rejection.
It does not solve an inverse problem. Time is the predicted output, not another
independent input. No temperature, supply or process-corner inputs are modeled.

QUICK START

Use Python 3.12 or newer. Tested here with Python 3.14.7, NumPy 2.5.4 and
SciPy 1.18.1. The exact dependency versions are in requirements.txt.
In an activated Python virtual environment, from this extracted folder:

    python -m pip install -r requirements.txt
    python verify_package.py
    python example.py
    python spline_network.py --charge 5000 --threshold 1200 --extrapolate

The last command should return approximately:
    delay_ns: 2.0544355788051907
    status: unvalidated_extrapolation
    method: onset_aligned_delay_continuation

That is the model's numerical prediction, not a measured reference value.
Matplotlib, PyTorch, the original CSV, and a running web server are not needed.

USING IT FROM PYTHON

    import json
    from pathlib import Path
    from spline_network import predict_network

    model = json.loads(Path("network_model.json").read_text())
    delay_ns, status = predict_network(model, 5000, 600)
    print(float(delay_ns), str(status))

The API accepts scalars or NumPy-broadcastable arrays. For example:

    delays, statuses = predict_network(
        model, [5000, 5000], [600, 1200], extrapolate=True
    )

API rejections return NaN and a reason. The CLI emits JSON null instead of NaN.
Keep the returned status with each prediction. A finite number alone does not
establish that a prediction meets an application error budget.

WHAT THE IMPLEMENTATION IS

1. A trained cubic B-spline network inside supported threshold bands.

   The architecture is [2, 4, 1]: two inputs, four hidden units and one output.
   Inputs are normalized log(charge / threshold) and normalized threshold.
   Each of the 12 edges learns a function

       phi(x) = a*x + sum_k c_k*B_k(x)

   with 24 cubic B-spline basis functions. Nodes add incoming edge functions
   and a bias. The final network output models log(delay / 1 ns); exponentiation
   gives a positive delay in ns. There are 305 fitted parameters in total.
   This is a small custom KAN-style network, not the PyKAN implementation.

   The coefficients are already in network_model.json. They were fitted with
   a delay-weighted squared log-error objective, a second-difference coefficient
   penalty of 1e-7, and tiny L2 regularization. Four recipes with two seeds each
   were compared using validation columns. The chosen recipe used seed 23 and
   a validation-selected 1350-iteration budget. The final full-LUT fit reached
   that budget; optimizer convergence or a global optimum was not established.

2. An explicit continuation rule where threshold data are missing.

   This rule is not learned by the network. At a fixed charge Q, evaluate its
   predictions at supported threshold anchors Ta and Tb, then calculate

       d(Q,T) = d(Q,Ta) + (T-Ta)/(Tb-Ta) * [d(Q,Tb) - d(Q,Ta)]

   For a gap, Ta and Tb are the nearest edges of its surrounding sampled bands.
   This linearly interpolates the final delays in ns. For a threshold outside
   the full range, Ta and Tb span the nearest end band and the same formula
   extrapolates. It is a secant continuation, not the network's boundary
   derivative. The current source bands are 200-250, 350-400, and 950-1000 e-.
   A fixed adjacent-threshold gap greater than 50 e- separates bands in code.

   Version 2 fills low-charge gaps using aligned anchor coordinates. With Sa
   and Sb the anchors' first recorded charges, calculate

       f = (T-Ta)/(Tb-Ta)
       S = Sa + f*(Sb-Sa)
       B = max(1.5*Tb, Sa, Sb)
       u = (Q-S)/(B-S)
       w = 1 - 3*u**2 + 2*u**3
       Qa = Q + w*(Sa-S)
       Qb = Q + w*(Sb-S)
       d(Q,T) = (1-f)*d(Qa,Ta) + f*d(Qb,Tb), for S <= Q < B

   This aligns the curve starts and fades the charge shifts to zero at B.
   The value and charge slope join continuously to the previous continuation.
   At and above B, all previously returned values are unchanged. Below S,
   there is still no prediction. First recorded charge is an availability
   proxy, not a physical trigger law. External threshold extrapolation is
   unchanged. predict_linear_continuation preserves v1 for comparisons.

   The original raw network oscillated in the wide threshold gaps and its tails
   could collapse or explode. The public predict_network function therefore
   uses final-delay continuation there. predict_raw_network / --raw-network
   preserves the original behavior for diagnosis only.

SUPPORT, GUARDS AND STATUSES

Inside a sampled band, the network is unchanged. At a recorded threshold, Q
must reach its first recorded charge. Between thresholds it must reach the
larger starting charge of the two neighboring columns. These availability
values are metadata in the model JSON, not a delay LUT.

For a threshold gap, Q must reach the interpolated first recorded charge S.
Anchor evaluations remain within their recorded charge availability. The old
525/1425-electron cutoffs now mark the end of alignment, not the start of gap
predictions. For example, at T=600 e-, S is approximately 594.55 e-.

External threshold continuation still requires BOTH anchors to be available
and Q at least 1.5 times the largest of T, Ta and Tb. This is a numerical
evaluation policy, not a derived physical trigger law.

Threshold extrapolation requires extrapolate=True / --extrapolate. Charge
above 100,000 e- is not supported, including with that flag. Nonfinite,
nonpositive, or otherwise unsupported predictions return no delay; values are
not clipped to appear plausible.

Common statuses:
  within_sampled_threshold_band   Network prediction in a sampled band.
  near_onset_prediction           Network prediction near onset; larger errors.
  unvalidated_gap_bridge         Linear interpolation across an unmeasured gap.
  unvalidated_onset_bridge       Low-charge gap prediction with aligned anchors.
  unvalidated_extrapolation      Explicit external threshold continuation.
  below_charge_guard             No prediction below recorded availability.
  below_estimated_onset          No prediction below the interpolated gap start.
  below_continuation_guard       No suitably supported continuation anchors.
  outside_model_range            External threshold requested without opt-in.
  unsupported_charge_extrapolation  Charge exceeds the available range.
  invalid_input                  Nonfinite or nonpositive input.
  insufficient_boundary_support  Too few retained thresholds for a secant.
  nonpositive_or_invalid_continuation  Continuation cannot return a valid delay.
  numerical_failure              Raw network evaluation was not finite/positive.

"Unvalidated" means there is no source delay at the requested threshold to
check against. Withheld-region tests support this rule on those tests, but do
not establish physical accuracy at arbitrary new thresholds. Neither being
inside a sampled band nor passing a guard certifies an error tolerance.

EVIDENCE AND LIMITS

Source: AFE_pixB_dspf_Tp27_timewalk_delay.csv, 9,561 finite entries at 33
thresholds in the three bands above. CSV delays were interpreted as seconds,
consistent with the supplied plot, and converted to ns. The source SHA-256 is
recorded in the model and validation_summary.json.

The full-data network fit has 9.44 ps RMS and 335.06 ps maximum error. All
9,561 predictions at original LUT entries are unchanged by the continuation.
These are fitting errors, not generalization measurements. On all 2,607
original withheld-column test points the raw network had 43.57 ps RMS error.

The original v1 continuation study refitted the same frozen recipe with entire regions
excluded. Its before/after errors use IDENTICAL returned points in each row:

  Region removed     Returned / total    Raw RMS ps    Continued RMS ps
  Middle 350-400          2684 / 3259         422.59               10.50
  Upper edge 980-1000     1207 / 1344         541.50                6.50
  Upper band 950-1000     2667 / 2965         318.19               92.65

The upper-band test trained only up to threshold 400. Its continued maximum
error was 226.85 ps on returned points. Declined points are counted separately;
the external-threshold rule still omits those onset cases. The complete
summary includes an isolated-column check where two unsupported points are
declined; its 30.70 ps RMS is therefore not the 2,607-point result above.

The v2 onset update reuses those saved fold networks and withheld observations.
It returns 572 previously declined middle-band points: 100.17 ps RMS error and
1,029.70 ps maximum error on the added points. Coverage grows from 2,684/3,259
to 3,256/3,259; three points remain below the estimated start. All previously
returned predictions are identical, retaining 10.50 ps RMS on those 2,684
points. Overall RMS including the added points is 43.06 ps. Other fold coverage
is unchanged. Do not compare the old and new aggregate errors as if they used
identical point sets. Additive and ratio alignment were explored on the same
development fold; the additive version had lower error and was selected.
Current results and the exact rule are under onset_alignment_update in the
validation summary; continued_folds remains the historical v1 evidence.

These are reused development diagnostics, not an independent final validation
or hardware certification. There is no specified application error budget.
Physically justified continuation, near-onset behavior, other operating
conditions and deployment performance remain open. Changing the threshold
input does not require rebuilding a LUT, but this does not establish adaptation
to a change in the underlying circuit response.

PACKAGE CONTENTS

  README.md                          Quick start, API and implementation overview.
  AGENTS.md                          Context and instructions for coding agents.
  spline_network.py                  Exact evaluator source used in the analysis.
  network_model.json                 Fitted coefficients and support metadata.
  requirements.txt                   Runtime dependencies only.
  example.py                         Scalar and batch usage.
  verify_package.py                  Standalone integrity/inference checks.
  reference_predictions.json         Fixed evaluator outputs, NOT measurements.
  continuation_v1_reference_predictions.json  Preserved pre-update outputs.
  validation_summary.json            Metrics, coverage and experiment protocol.
  delay_continuation_curves.html      Current standalone curves with LUT markers.
  onset_holdouts.png                 Current low-charge withheld-LUT comparison.
  continuation_comparison.png        Historical v1 raw/continued comparison.
  continuation_holdouts.png          Historical v1 withheld-region comparison.
  continuation_thresholds.png        Historical v1 truncated threshold curves.
  manifest.json                      File hashes for detecting changed snapshots.

verify_package.py checks that the package runs and reproduces its fixed
reference outputs. Passing it does not independently validate physical accuracy.
The manifest detects file changes; it is not a digital signature.

Send the ZIP itself to a colleague and keep its files together when extracting.
A localhost report URL points to the sender's computer and is not a shared host.
