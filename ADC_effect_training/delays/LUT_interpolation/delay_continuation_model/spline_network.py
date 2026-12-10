"""A small [2, width, 1] KAN-style network with cubic spline edge functions.

Each edge is a learned linear term plus a learned B-spline. Edge functions
extend along their endpoint tangents outside their spline domains. The output
is exp(network output), measured in ns. Raw internal extension is unreliable.
The public evaluator aligns low-charge gap curves by their first recorded
charges, then blends into final-delay continuation at higher charge.
These remain unvalidated empirical assumptions.
Training uses analytic backpropagation and SciPy L-BFGS; no autodiff framework.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize


class SplineNetwork:
    def __init__(self, size=24, width=4):
        self.size, self.width = size, width
        self.features = 2*size + 3
        knots = np.r_[np.full(4, -1.), np.linspace(-1, 1, size-2)[1:-1], np.ones(4)]
        self.knots = knots
        self.derivative = BSpline(knots, np.eye(size), 3).derivative()
        differences = np.diff(np.eye(size), n=2, axis=0)
        self.penalty = differences.T @ differences
        self.parameter_count = self.features*width + width*size + width + 1

    def basis(self, values, derivative=False):
        shape = values.shape
        x = np.asarray(values).ravel()
        clipped = np.clip(x, -1, 1)
        b = BSpline.design_matrix(clipped, self.knots, 3).toarray()
        d = self.derivative(clipped)
        b += (x-clipped)[:, None]*d
        b = b.reshape(*shape, self.size)
        return (b, d.reshape(*shape, self.size)) if derivative else b

    def prepare(self, x):
        b = self.basis(x)
        return np.column_stack((b[:, 0], b[:, 1], x, np.ones(len(x))))

    def unpack(self, parameters):
        stop = self.features*self.width
        stop2 = stop+self.width*self.size
        return (parameters[:stop].reshape(self.features, self.width),
                parameters[stop:stop2].reshape(self.width, self.size),
                parameters[stop2:-1], parameters[-1])

    def forward(self, parameters, features, gradient=False):
        w, c, linear, bias = self.unpack(parameters)
        hidden = features @ w
        if gradient:
            b, db = self.basis(hidden, derivative=True)
        else:
            b = self.basis(hidden)
        output = bias + hidden @ linear + np.einsum("nhk,hk->n", b, c)
        return (output, hidden, b, db) if gradient else output

    def objective(self, parameters, features, target, weights, smoothing):
        w, c, linear, _ = self.unpack(parameters)
        output, hidden, b, db = self.forward(parameters, features, gradient=True)
        residual = output-target
        loss = np.sum(weights*residual**2)
        back = 2*weights*residual
        grad_c = np.einsum("n,nhk->hk", back, b)
        grad_linear = hidden.T @ back
        grad_bias = back.sum()
        grad_hidden = back[:, None]*(linear + np.einsum("nhk,hk->nh", db, c))
        grad_w = features.T @ grad_hidden
        # Penalize curvature in every spline edge, keeping both linear and bias
        # terms free of the curvature penalty. Tiny L2 resolves redundant terms.
        for start in (0, self.size):
            edge = w[start:start+self.size]
            loss += smoothing*np.sum(edge*(self.penalty @ edge))
            grad_w[start:start+self.size] += 2*smoothing*(self.penalty @ edge)
        loss += smoothing*np.sum(c*(c @ self.penalty))
        grad_c += 2*smoothing*(c @ self.penalty)
        gradient = np.r_[grad_w.ravel(), grad_c.ravel(), grad_linear, grad_bias]
        loss += 1e-10*np.dot(parameters, parameters)
        gradient += 2e-10*parameters
        return float(loss), gradient

    def initialize(self, features, target, seed):
        rng = np.random.default_rng(seed)
        w = np.zeros((self.features, self.width))
        w[:2*self.size] = rng.normal(0, .015, (2*self.size, self.width))
        # Diverse initial directions help learn combinations of the two inputs.
        directions = np.array([[.65, .15], [.65, -.15], [.4, .5], [.4, -.5]])
        w[-3:-1] = directions[:self.width].T
        # Solve against pure input directions to avoid huge initial coefficients
        # arising from nearly dependent random spline perturbations.
        raw_fit = np.linalg.lstsq(features[:, -3:], target, rcond=None)[0]
        linear = np.linalg.lstsq(w[-3:-1], raw_fit[:2], rcond=None)[0]
        return np.r_[w.ravel(), rng.normal(0, .005, self.width*self.size), linear, raw_fit[-1]]


def transform(model, charge, threshold):
    raw = np.log(charge/threshold)
    lo, hi = model["coordinate_bounds"]
    x = 2*(raw-lo)/(hi-lo)-1
    tlo, thi = model["threshold_basis_bounds_e"]
    t = 2*(threshold-tlo)/(thi-tlo)-1
    return np.column_stack((x, t))


def fit_network(network, x, delay, config, seed, validation=None, maxiter=1600):
    features = network.prepare(x)
    target = np.log(delay)
    weights = delay**config["weight_power"]
    weights /= weights.sum()
    parameters = network.initialize(features, target, seed)
    iteration = 0
    best_iteration, best_score, best_parameters = 0, np.inf, parameters.copy()
    history = []
    start = time.monotonic()
    if validation is not None:
        val_features = network.prepare(validation[0])
        val_delay = validation[1]

    def callback(current, final=False):
        nonlocal iteration, best_iteration, best_score, best_parameters
        if not final:
            iteration += 1
        if validation is not None and (iteration % 50 == 0 or final):
            pred = np.exp(network.forward(current, val_features))
            score = float(np.sqrt(np.mean((pred-val_delay)**2))*1000)
            history.append({"iteration": iteration, "validation_rmse_ps": score})
            if np.isfinite(score) and score < best_score:
                best_score, best_parameters, best_iteration = score, current.copy(), iteration

    result = minimize(network.objective, parameters,
                      args=(features, target, weights, config["smoothing"]), jac=True,
                      method="L-BFGS-B", callback=callback,
                      options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-13,
                               "gtol": 1e-8, "maxls": 30})
    callback(result.x, final=True)
    if validation is None:
        best_parameters, best_iteration = result.x, int(result.nit)
    metadata = {"seed": seed, "iterations": int(result.nit), "best_iteration": best_iteration,
                "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
                "final_objective": float(result.fun),
                "gradient_infinity_norm": float(np.max(abs(result.jac))),
                "seconds": time.monotonic()-start, "validation_history": history}
    return best_parameters, metadata


def predict_raw_network(model, charge_e, threshold_e, extrapolate=False):
    """Evaluate the original network, retaining its failed extension for diagnosis."""
    charge, threshold = np.broadcast_arrays(np.asarray(charge_e, dtype=float),
                                            np.asarray(threshold_e, dtype=float))
    shape = charge.shape
    charge, threshold = charge.ravel(), threshold.ravel()
    result = np.full(len(charge), np.nan)
    status = np.full(len(charge), "outside_model_range", dtype="U40")
    valid = np.isfinite(charge) & np.isfinite(threshold) & (charge > 0) & (threshold > 0)
    status[~valid] = "invalid_input"
    observed = np.asarray(model["observed_thresholds_e"])
    starts = np.asarray(model["first_recorded_charge_e"])
    in_threshold = (threshold >= observed[0]) & (threshold <= observed[-1])
    inside = valid & in_threshold & (charge <= model["maximum_charge_e"])
    right = np.searchsorted(observed, threshold).clip(0, len(observed)-1)
    left = np.maximum(right-1, 0)
    exact = threshold == observed[right]
    guard = np.where(exact, starts[right], np.maximum(starts[left], starts[right]))
    # Permit omitted columns within a sampled 50-electron-wide band.
    gap = ~exact & (observed[right]-observed[left] > 50)
    guard = np.where(gap, np.maximum(guard, 1.5*threshold), guard)
    status[inside & (charge < guard)] = "below_charge_guard"
    evaluate = inside & (charge >= guard)
    status[evaluate] = np.where(gap[evaluate], "unvalidated_threshold_gap", "within_sampled_threshold_band")
    status[evaluate & ~gap & (charge <= 1.5*threshold)] = "near_onset_prediction"
    if extrapolate:
        # Outside the available charge/threshold range, only demonstrate tails
        # away from nominal onset. This is not a learned trigger boundary.
        extra = valid & ~inside & (charge >= 1.5*threshold)
        evaluate |= extra
        status[extra] = "unvalidated_extrapolation"
    if np.any(evaluate):
        network = SplineNetwork(model["basis_size"], model["width"])
        x = transform(model, charge[evaluate], threshold[evaluate])
        log_delay = network.forward(np.asarray(model["parameters"]), network.prepare(x))
        with np.errstate(over="ignore", under="ignore"):
            result[evaluate] = np.exp(log_delay)
        invalid = evaluate & (~np.isfinite(result) | (result <= 0))
        status[invalid] = "numerical_failure"
        result[invalid] = np.nan
    return result.reshape(shape), status.reshape(shape)


def predict_linear_continuation(model, charge_e, threshold_e, extrapolate=False):
    """Continue final delay values across threshold gaps and beyond end bands.

    Within each sampled band, use the trained network unchanged. Across gaps,
    blend predictions at the nearest band edges. Outside the threshold range,
    extend the secant across the adjacent sampled band. Both anchors must be
    away from onset (Q >= 1.5*T) and inside the recorded charge coverage.
    This is an empirical continuation assumption, not a physical response law.
    """
    charge, threshold = np.broadcast_arrays(np.asarray(charge_e, dtype=float),
                                            np.asarray(threshold_e, dtype=float))
    shape = charge.shape
    charge, threshold = charge.ravel(), threshold.ravel()
    result, status = predict_raw_network(model, charge, threshold)
    observed = np.asarray(model["observed_thresholds_e"])
    starts = np.asarray(model["first_recorded_charge_e"])
    # The source has three 50-electron-wide bands. This fixed grouping rule
    # allows missing individual columns inside a band without using their labels.
    gaps = np.flatnonzero(np.diff(observed) > 50)
    bands = list(zip(np.r_[0, gaps+1], np.r_[gaps, len(observed)-1]))
    regions = [(left, left+1, (threshold > observed[left]) & (threshold < observed[left+1]),
                "unvalidated_gap_bridge") for left in gaps]
    if extrapolate:
        regions.extend([(bands[0][0], bands[0][1], threshold < observed[0], "unvalidated_extrapolation"),
                        (bands[-1][0], bands[-1][1], threshold > observed[-1], "unvalidated_extrapolation")])
    valid = np.isfinite(charge) & np.isfinite(threshold) & (charge > 0) & (threshold > 0)
    for left, right, region, label in regions:
        requested = region & valid & (charge <= model["maximum_charge_e"])
        result[requested] = np.nan
        status[requested] = "below_continuation_guard"
        eligible = requested & (charge >= np.maximum(1.5*np.maximum(threshold, observed[right]),
                                                     max(starts[left], starts[right])))
        if left == right:
            status[eligible] = "insufficient_boundary_support"
            continue
        if np.any(eligible):
            low, _ = predict_raw_network(model, charge[eligible], observed[left])
            high, _ = predict_raw_network(model, charge[eligible], observed[right])
            fraction = (threshold[eligible]-observed[left])/(observed[right]-observed[left])
            prediction = low + fraction*(high-low)
            accepted = np.isfinite(prediction) & (prediction > 0)
            result[eligible] = np.where(accepted, prediction, np.nan)
            status[eligible] = np.where(accepted, label, "nonpositive_or_invalid_continuation")
    # No charge-tail law has been established by the threshold-continuation test.
    status[valid & (charge > model["maximum_charge_e"])] = "unsupported_charge_extrapolation"
    return result.reshape(shape), status.reshape(shape)


def predict_network(model, charge_e, threshold_e, extrapolate=False):
    """Continue delay with a threshold-dependent start for low-charge gaps.

    Interpolate the anchors' first recorded charges to estimate the new curve's
    start S. Near S, evaluate both anchor curves at equal charge offsets from
    their own starts. A cubic smoothstep fades these horizontal shifts to zero
    at the old continuation boundary. Existing finite predictions are preserved.
    First-recorded charge is an availability proxy, not a physical trigger law.
    """
    charge, threshold = np.broadcast_arrays(np.asarray(charge_e, dtype=float),
                                            np.asarray(threshold_e, dtype=float))
    shape = charge.shape
    charge, threshold = charge.ravel(), threshold.ravel()
    result, status = predict_linear_continuation(model, charge, threshold, extrapolate)
    observed = np.asarray(model["observed_thresholds_e"])
    starts = np.asarray(model["first_recorded_charge_e"])
    valid = (np.isfinite(charge) & np.isfinite(threshold) & (charge > 0)
             & (threshold > 0) & (charge <= model["maximum_charge_e"]))
    for left in np.flatnonzero(np.diff(observed) > 50):
        right = left+1
        fraction = (threshold-observed[left])/(observed[right]-observed[left])
        boundary = starts[left]+fraction*(starts[right]-starts[left])
        end = max(1.5*observed[right], starts[left], starts[right])
        requested = valid & (threshold > observed[left]) & (threshold < observed[right])
        status[requested & (charge < boundary)] = "below_estimated_onset"
        eligible = requested & (charge >= boundary) & (charge < end)
        if not np.any(eligible):
            continue
        progress = (charge[eligible]-boundary[eligible])/(end-boundary[eligible])
        shift_weight = 1-3*progress**2+2*progress**3
        # The constructed shifts stay inside both anchor curves. The maximum
        # only absorbs floating-point roundoff at their exact first samples.
        q_left = np.maximum(starts[left], charge[eligible]+shift_weight*(starts[left]-boundary[eligible]))
        q_right = np.maximum(starts[right], charge[eligible]+shift_weight*(starts[right]-boundary[eligible]))
        low, _ = predict_raw_network(model, q_left, observed[left])
        high, _ = predict_raw_network(model, q_right, observed[right])
        prediction = low+fraction[eligible]*(high-low)
        accepted = np.isfinite(prediction) & (prediction > 0)
        result[eligible] = np.where(accepted, prediction, np.nan)
        status[eligible] = np.where(accepted, "unvalidated_onset_bridge", "nonpositive_or_invalid_continuation")
    return result.reshape(shape), status.reshape(shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charge", type=float, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--extrapolate", action="store_true", help="Allow unvalidated threshold continuation beyond the LUT range")
    parser.add_argument("--raw-network", action="store_true", help="Reproduce the unreliable original network extension for diagnosis")
    args = parser.parse_args()
    if not np.isfinite(args.charge) or not np.isfinite(args.threshold):
        parser.error("charge and threshold must be finite")
    model = json.loads(Path(__file__).with_name("network_model.json").read_text())
    evaluator = predict_raw_network if args.raw_network else predict_network
    value, status = evaluator(model, args.charge, args.threshold, args.extrapolate)
    print(json.dumps({"charge_e": args.charge, "threshold_e": args.threshold,
                      "delay_ns": float(value) if np.isfinite(value) else None,
                      "status": str(status),
                      "method": "raw_network" if args.raw_network else "onset_aligned_delay_continuation"}, allow_nan=False))
