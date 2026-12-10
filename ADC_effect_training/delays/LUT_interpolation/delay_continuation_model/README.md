# Delay approximator with onset-aligned threshold continuation

A fitted **forward** model: **charge + nominal threshold (electrons) → comparator delay (nanoseconds) + support status**. Prediction needs only the Python evaluator and fitted JSON coefficients; the original LUT and retraining are unnecessary.

**For coding agents:** read [AGENTS.md](AGENTS.md) before changing this package. [README.txt](README.txt) contains the detailed implementation notes, training history, status definitions and validation results.

## Quick start

Use Python 3.12 or newer in a virtual environment. This snapshot was tested with Python 3.14.7, NumPy 2.5.4 and SciPy 1.18.1. From the extracted directory:

```bash
python -m pip install -r requirements.txt
python verify_package.py
python example.py
python spline_network.py --charge 5000 --threshold 1200 --extrapolate
```

The last command returns approximately **2.0544355788 ns**, with status `unvalidated_extrapolation`. This is a model output, not a measured reference delay. The verification command checks file integrity, 80 current inference cases and 80 preserved v1 cases without loading a LUT.

## Python API

```python
import json
from pathlib import Path
from spline_network import predict_network

model = json.loads(Path("network_model.json").read_text())
delays_ns, statuses = predict_network(
    model,
    charge_e=[1000, 5000, 5000],
    threshold_e=[600, 600, 1200],
    extrapolate=True,
)
print(delays_ns)
print(statuses)
```

Inputs can be scalars or NumPy-broadcastable arrays. The API returns `NaN` for declined predictions; the CLI returns JSON `null`. Preserve the accompanying status.

## What the model implements

| Requested threshold | Computation |
| --- | --- |
| Inside a sampled band | A trained cubic B-spline network with architecture `[2, 4, 1]` and 305 parameters |
| In a gap between sampled bands, near the curve start | Align neighboring anchor curves by their first recorded charges, blend final delays, and smoothly remove the alignment at higher charge |
| In a gap between sampled bands, above the alignment region | Linear interpolation of final delay values at the neighboring band edges, at fixed charge |
| Outside the threshold range | With explicit opt-in, extend the secant across the nearest sampled end band, at fixed charge |

The network takes normalized `log(charge / threshold)` and threshold. Each edge learns a linear term plus 24 cubic B-spline basis functions. The network outputs log-delay, which is exponentiated to obtain nanoseconds.

The continuation rule is separate from training. Above the low-charge alignment region:

```text
d(Q,T) = d(Q,Ta) + (T-Ta)/(Tb-Ta) * [d(Q,Tb) - d(Q,Ta)]
```

Near onset, let `Sa` and `Sb` be the first recorded charges at anchors `Ta` and `Tb`:

```text
f = (T-Ta)/(Tb-Ta)
S = Sa + f*(Sb-Sa)                 # estimated curve start
B = max(1.5*Tb, Sa, Sb)            # return to the previous rule here
u = (Q-S)/(B-S)
w = 1 - 3*u**2 + 2*u**3
Qa = Q + w*(Sa-S)
Qb = Q + w*(Sb-S)
d(Q,T) = (1-f)*d(Qa,Ta) + f*d(Qb,Tb)    for S <= Q < B
```

This removes the former blanket starts of 525 and 1,425 electrons. Each gap curve now starts at `S`, interpolated from the surrounding curves' first recorded charges. For example, at threshold 600 e−, predictions begin at about 594.55 e−. Below `S`, the evaluator still declines. The alignment fades with a continuous slope into the existing fixed-charge continuation at `B`; all previously finite predictions and fitted coefficients are unchanged.

First recorded charge describes data availability; it is not a known physical trigger. The raw network's internal extrapolation produced oscillations and collapsing tails, so `predict_network` uses these explicit rules. `predict_raw_network` / `--raw-network` retain the original network behavior for diagnosis, and `predict_linear_continuation` reproduces the previous guarded v1 evaluator.

## Coverage and limitations

- Source thresholds occupy **200–250, 350–400 and 950–1000 electrons**. The source has 9,561 finite delay entries.
- Charge above **100,000 electrons** is unsupported, even with `--extrapolate`.
- Low-charge gap predictions carry `unvalidated_onset_bridge`; requests below the estimated start carry `below_estimated_onset`. Higher-charge gaps retain `unvalidated_gap_bridge`.
- External-threshold continuation is unchanged: it requires available anchors and charge at least **1.5 times the largest requested or anchor threshold**. It remains opt-in.
- Gap and external predictions remain **unvalidated** at the requested thresholds. A smooth, positive prediction does not establish physical accuracy or satisfy an unspecified error budget.
- The original full-LUT fit is unchanged: **9.44 ps RMS fitting error**, with **335.06 ps maximum error**. Those are training errors.
- Whole-region tests improved on identical returned points, with exclusions reported separately. They reuse development data and do not certify arbitrary extrapolation or hardware performance.
- On the withheld middle band (350–400 e−), this update returns **572 additional points** with **100.17 ps RMS** and **1,029.70 ps maximum error**. It returns 3,256/3,259 points overall; three remain below the estimated start. The previous 2,684 predictions retain their 10.50 ps RMS error exactly. Including the added, harder points gives 43.06 ps RMS overall. The alignment choice reused this development fold; this is not independent validation.

## Evidence and files

| File | Purpose |
| --- | --- |
| [spline_network.py](spline_network.py) | Public evaluator, raw diagnostic network and fitting helper |
| [network_model.json](network_model.json) | Fitted coefficients, normalization and support metadata |
| [example.py](example.py) | Portable scalar/batch usage |
| [verify_package.py](verify_package.py) | Snapshot integrity and inference-parity checks |
| [reference_predictions.json](reference_predictions.json) | Fixed software outputs, **not measured ground truth** |
| [continuation_v1_reference_predictions.json](continuation_v1_reference_predictions.json) | Preserved pre-update outputs for comparison |
| [validation_summary.json](validation_summary.json) | Metrics, coverage counts and experimental protocol |
| [README.txt](README.txt) | Detailed implementation, status definitions and validation notes |
| [AGENTS.md](AGENTS.md) | Instructions and context for a colleague's coding agent |

Current plots: [standalone HTML with 80 threshold curves and LUT markers](delay_continuation_curves.html), and [low-charge predictions against withheld LUT data](onset_holdouts.png).

Historical v1 plots, **before onset alignment**: [raw versus continued predictions](continuation_comparison.png), [withheld-region tests](continuation_holdouts.png), and [old truncated threshold curves](continuation_thresholds.png).

This ZIP is an inference handoff. It does not include the original LUT or the full training/evaluation pipeline, so it cannot reproduce the scientific validation from scratch by itself. Send the ZIP file itself and keep its files together when extracting; a sender's localhost URL is not shared hosting.
