"""Comparator time-walk, applied inside the training loop.

Three pieces:

  DelayCurves      holds one 1-D delay curve per threshold as tf.Variables, and
                   rebuilds them from the fitted continuation model whenever the
                   thresholds move. Only three thresholds exist at any moment, so
                   a surface is unnecessary: three curves over charge is exact in
                   the threshold axis and interpolates only along charge, where
                   the model is smooth and densely sampled.

  DelayShiftLayer  per pixel: Q_in from the waveform peak, k_max from the current
                   thresholds, delay from the matching curve, then the pixel's
                   whole trace is shifted by round(d / 0.2 ns).

  WindowMaxLayer   the running maximum inside the 12.5 ns auto-zero window, on
                   the ALREADY-SHIFTED trace. Digitized with the same thresholds
                   it becomes the level cap: a crossing that lands outside the
                   window cannot register.

The delay carries no gradient. It is looked up, not learned, and k_max is a
discrete argmax over the thresholds, so differentiating it would need a second
relaxation on top of the soft quantizer. Instead the curves are refreshed once
per epoch from the thresholds as they stand, which is alternating optimisation:
it settles where the thresholds and the delays agree with each other.

Declines: the fitted model returns NaN below a column's first recorded charge
rather than inventing a value. Those pixels fall back to the highest threshold
that both fires AND returns a finite delay, which is the physical reading of
"the crossing does not register" rather than an arbitrary clamp.
"""
import json
import os
import sys

import numpy as np
import tensorflow as tf

CvG = 0.058          # mV per electron
DT = 0.2             # ns per slice
WINDOW_NS = 12.5     # auto-zero window
N_WINDOW = int(WINDOW_NS / DT) + 1          # slices with t <= 12.5 ns -> 0..62

_PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'ADC_effect_training', 'delays', 'LUT_interpolation',
                    'delay_continuation_model')

# Charge grid, regular in log10 so the in-graph lookup can use a regular-grid
# interpolator. 200 e- is below every column's first recorded charge and 1e5 is
# the model's hard upper support limit.
Q_LO, Q_HI, N_Q = 200.0, 100000.0, 2000
QGRID = np.logspace(np.log10(Q_LO), np.log10(Q_HI), N_Q)

DECLINED = 1e6       # sentinel ns: shifts the sample off the end of the trace


def _load_model():
    if _PKG not in sys.path:
        sys.path.insert(0, _PKG)
    from spline_network import predict_network          # noqa: E402
    with open(os.path.join(_PKG, 'network_model.json')) as f:
        return predict_network, json.load(f)


class DelayCurves:
    """Three charge->delay curves, rebuilt whenever the thresholds move.

    Holds them as tf.Variables so the graph reads the current values without
    being retraced. `status_fractions` reports where the thresholds sit relative
    to the LUT's sampled bands, which is the only way an out-of-coverage
    excursion is visible at all: an unvalidated extrapolation looks exactly like
    a good prediction from the outside.
    """

    def __init__(self, n_thresholds=3, extrapolate=True):
        self._predict, self._model = _load_model()
        self.n = n_thresholds
        # The cold start samples thresholds across 12-160 mV, i.e. 207-2759 e-,
        # while the LUT covers only 200-250, 350-400 and 950-1000 e-. With the
        # continuation disabled the model declines everything outside those
        # bands and the delay silently switches off, which would quietly remove
        # the effect under study. Enabled, out-of-band thresholds get the
        # documented secant continuation, flagged `unvalidated_extrapolation`
        # and visible in the per-epoch status log.
        self.extrapolate = extrapolate
        self.curves = tf.Variable(np.zeros((n_thresholds, N_Q), np.float32),
                                  trainable=False, name='delay_curves')
        self.thresholds_e = tf.Variable(np.zeros((n_thresholds,), np.float32),
                                        trainable=False, name='delay_curve_thresholds')
        self.last_status = {}

    def refresh(self, thresholds_mV):
        """Rebuild from thresholds in mV. Returns the status fractions."""
        th_e = np.asarray(thresholds_mV, dtype=np.float64) / CvG
        out, status = [], {}
        for T in th_e:
            d, s = self._predict(self._model, QGRID, np.full_like(QGRID, T),
                                 extrapolate=self.extrapolate)
            d = np.where(np.isfinite(d), d, DECLINED)
            out.append(d.astype(np.float32))
            for st in np.atleast_1d(s):
                status[str(st)] = status.get(str(st), 0) + 1
        self.curves.assign(np.stack(out))
        self.thresholds_e.assign(th_e.astype(np.float32))
        tot = sum(status.values())
        self.last_status = {k: v / tot for k, v in sorted(status.items())}
        return self.last_status


class DelayShiftLayer(tf.keras.layers.Layer):
    """(B,H,W,T) mV -> (B,H,W,T) mV, each pixel's trace shifted by its own delay.

    The shift is applied to the WAVEFORM rather than to the sampling, because the
    delay is per pixel while the router picks one pair of readout times for the
    whole array. Slices that would come from before the start of the trace read
    zero rather than clamping to the first sample.
    """

    def __init__(self, curves: DelayCurves, **kwargs):
        super().__init__(**kwargs)
        self.cv = curves
        self._logq_lo = float(np.log10(Q_LO))
        self._logq_hi = float(np.log10(Q_HI))

    def _interp(self, k, q):
        """Curve k sampled at charge q (both arbitrary shape), regular in log10 q."""
        import tensorflow_probability as tfp
        lq = tf.math.log(tf.maximum(q, Q_LO)) / tf.math.log(10.0)
        return tfp.math.interp_regular_1d_grid(
            x=lq, x_ref_min=self._logq_lo, x_ref_max=self._logq_hi,
            y_ref=self.cv.curves[k], fill_value='constant_extension')

    def call(self, x):
        T = tf.shape(x)[-1]
        peak_mV = tf.reduce_max(x, axis=-1)                       # (B,H,W)
        q = peak_mV / CvG

        # highest threshold that both fires AND returns a finite delay
        d = tf.zeros_like(peak_mV)
        for k in range(self.cv.n):
            th_mV = self.cv.thresholds_e[k] * CvG
            dk = self._interp(k, q)
            usable = tf.logical_and(peak_mV >= th_mV, dk < DECLINED / 2.0)
            d = tf.where(usable, dk, d)

        s = tf.cast(tf.round(d / DT), tf.int32)                   # (B,H,W)
        src = tf.range(T)[None, None, None, :] - s[..., None]     # (B,H,W,T)
        gathered = tf.gather(x, tf.clip_by_value(src, 0, T - 1), batch_dims=3)
        return tf.where(src >= 0, gathered, tf.zeros_like(gathered))

    def compute_output_shape(self, input_shape):
        return input_shape


class WindowMaxLayer(tf.keras.layers.Layer):
    """(B,H,W,T) -> (B,H,W,1): the peak inside the 12.5 ns auto-zero window.

    Digitizing this with the same thresholds gives the level cap, so a crossing
    that lands outside the window cannot register. Run on the shifted trace,
    where a crossing happens at t_k + d_k, which is exactly what the window tests.
    """

    def call(self, x):
        return tf.reduce_max(x[..., :N_WINDOW], axis=-1, keepdims=True)

    def compute_output_shape(self, input_shape):
        return tuple(input_shape[:-1]) + (1,)


# Every status the continuation model can return. The log writes ALL of these,
# every epoch, zero-filled when absent.
#
# This is fixed rather than derived from the first epoch's status dict because
# the set of categories CHANGES as the thresholds move: run 1 (seed 83679653)
# started with 8 categories and ended with 5, and the writer -- which took its
# header from epoch 0 but each row from that epoch's own sorted keys -- silently
# shifted the values left into the wrong columns for 9,171 of 10,000 rows. The
# numbers were all individually correct and all attributed to the wrong status,
# which is worse than missing data: it reads as a clean trend.
DELAY_STATUSES = (
    # Emitted when the thresholds themselves are non-finite, i.e. the run has
    # already NaN'd and refresh() has nothing to evaluate against. Listed so the
    # CSV keeps a column for it instead of dropping the one status a dead run
    # ever reports; it should never appear in a healthy run.
    'invalid_input',
    'below_charge_guard',
    'below_continuation_guard',
    'below_estimated_onset',
    'near_onset_prediction',
    'unvalidated_extrapolation',
    'unvalidated_gap_bridge',
    'unvalidated_onset_bridge',
    'within_sampled_threshold_band',
)


class DelayRefreshCallback(tf.keras.callbacks.Callback):
    """Rebuild the delay curves at each epoch start from the live thresholds.

    Logs the status breakdown every epoch. Without it an out-of-band excursion is
    invisible, because the continuation rules return a plausible number rather
    than failing.

    The quantizer and router are passed as OBJECTS, not names: the model is
    wrapped in MDMM before fitting, so get_layer() on self.model would not reach
    them.
    """

    def __init__(self, curves: DelayCurves, quantizer, router=None,
                 log_path=None, verbose=1, per_batch=False):
        super().__init__()
        self.cv = curves
        self.q = quantizer
        self.router = router
        self.log_path = log_path
        self.verbose = verbose
        # per_batch: rebuild before EVERY training step instead of once an epoch.
        # The thresholds take one gradient step per batch, so a once-an-epoch
        # LUT is up to (steps_per_epoch - 1) updates stale by the time the epoch
        # ends -- and the validation pass, which runs last, sees the staleset
        # version of all. Measured cost is 39 ms per refresh, i.e. ~1.25 s on a
        # 32-step epoch against ~28 s of compute (+4.5%).
        #
        # Validation is covered without extra work: on_train_batch_begin does not
        # fire during evaluation, so the val pass uses the curves left by the
        # last TRAINING step of the epoch, which is the freshest they get.
        self.per_batch = per_batch

    def _thresholds_mV(self):
        return np.asarray(self.q.thresholds.numpy(), dtype=np.float64).ravel()

    def on_train_batch_begin(self, batch, logs=None):
        # Silent and unlogged by design: the CSV stays one row per epoch, so the
        # delay-status history remains comparable with every earlier campaign.
        if self.per_batch:
            self.cv.refresh(self._thresholds_mV())

    def on_epoch_begin(self, epoch, logs=None):
        th = self._thresholds_mV()
        status = self.cv.refresh(th)
        idx = self.router.selected_indices() if self.router is not None else []
        if self.verbose:
            frac = "  ".join(f"{k}={v*100:.1f}%" for k, v in status.items())
            print(f"[delay] epoch {epoch}: thr(mV)={np.round(th, 4).tolist()} "
                  f"slices={idx}  {frac}", flush=True)
        if self.log_path:
            import csv
            # A status the canonical list does not know about would otherwise be
            # dropped without trace. Loud, because it means the model gained a
            # category and DELAY_STATUSES needs updating.
            unknown = set(status) - set(DELAY_STATUSES)
            if unknown:
                print(f"[delay] WARNING unrecognised status {sorted(unknown)} "
                      f"-- add it to DELAY_STATUSES", flush=True)
            new = not os.path.exists(self.log_path)
            with open(self.log_path, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['epoch'] + [f'thr{i}_mV' for i in range(len(th))]
                               + [f'slice{i}' for i in range(len(idx))]
                               + list(DELAY_STATUSES))
                # Fixed column order, zero-filled: a category that is absent this
                # epoch genuinely has zero of the charge grid in it.
                w.writerow([epoch] + list(np.round(th, 6)) + list(idx)
                           + [round(status.get(k, 0.0), 6) for k in DELAY_STATUSES])
