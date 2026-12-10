"""Comparator time-walk delay applied to the two-sample ADC readout.

Self-contained extract of what we run, with the LUT as the only external input
(VIZARD_ADC_LUT_PixB_27c_global.csv, 2D format: a Qin_e index column plus one
Qth_<n> column per threshold, blank where untabulated, delays in seconds).

Model, per pixel:

  Q_in    = peak of the mV waveform / CvG                  (peak, not plateau)
  k_max   = highest threshold the waveform reaches
  d       = LUT[column(k_max)] at the tabulated row nearest Q_in
  i       = round( (T + shift - d) / 0.2 )                 T = 2 ns and 5 ns
  X_mV    = w[i],  or 0 if T + shift - d <= 0
  cap     = highest k whose t_k + d_k <= 12.5 ns
  level   = min( digitize(X_mV, thresholds), cap )

Notes on the choices, since they are the parts worth arguing with:

  * ONE delay per pixel, taken at its highest reached threshold, not three. The
    LUT gives a delay per threshold, but a single value is what makes a rigid
    slide of the sampling well defined. It over-delays the lower thresholds
    slightly, which is the conservative direction. Delays are NOT summed across
    thresholds: the delay at Qth_k already includes the lower-threshold path.
  * NO interpolation anywhere. The waveforms are 200 ps native (downsampled from
    10 ps before being written), and the data generator selects slices by integer
    index, so the model only ever sees stored slice values. Rounding the index
    also quantises the delay to 200 ps, which is deliberate.
  * The 12.5 ns auto-zero window is FIXED and does not move with the readout
    shift: it is a property of the front-end reset, not of where the ADC samples.
    So the cap is identical across shifts.
  * Output is LEVELS, not mV, because a window cap cannot be expressed as a
    voltage without fabricating one.

Thresholds below are the ones our MDMM training settled on, in mV. They convert
to 224.2 / 377.6 / 985.1 e- through CvG, and the LUT is tabulated on a 25 e- grid,
so they snap to columns 225 / 375 / 975.
"""
import numpy as np
import pandas as pd

CvG = 0.058                                  # mV per electron (58 uV/e-)
DT = 0.2                                     # ns per time slice
NT = 100                                     # slices per waveform (20 ns)
WINDOW = 12.5                                # ns, auto-zero window (fixed)
THRESHOLDS_MV = [13.001228, 21.901985, 57.135010]
SAMPLE_TIMES_NS = [2.0, 5.0]


# ---------------------------------------------------------------- LUT loading

def load_lut(path, thresholds_mV=THRESHOLDS_MV, grid25=True):
    """-> (columns, points). points[k] is the (Q_in, delay_ns) pairs for threshold k.

    Columns are restricted to the 25 e- grid. The table also carries finer
    off-grid columns nearer arbitrary thresholds, but they are near-threshold
    patches rather than full columns (Qth_984 holds two cells), and mixing them
    in would make the assumed threshold drift with Q_in.
    """
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.startswith('Qth_')]
    qth = np.array([int(c.split('_')[1]) for c in cols])
    order = np.argsort(qth)
    qth, D = qth[order], df[cols].values[:, order].astype(float) * 1e9   # s -> ns
    qin = df['Qin_e'].values.astype(float)

    columns, points = [], []
    for mv in thresholds_mV:
        allowed = np.array([t for t in qth if t % 25 == 0]) if grid25 else qth
        col = int(allowed[np.argmin(np.abs(allowed - mv / CvG))])
        v = D[:, int(np.where(qth == col)[0][0])]
        ok = np.isfinite(v)                   # holes are interior, not just at edges
        columns.append(col)
        points.append((qin[ok], v[ok]))
    return columns, points


def nearest_row(ch, d, q):
    """Delay at the tabulated row closest to q. Clamps at both ends.

    The low-end clamp matters: column 225 starts at Q_in = 250 e- while the
    threshold is 224.2 e-, so every pixel between the two collects on that first
    row and inherits its 15.867 ns. Those are past the 12.5 ns window anyway.
    """
    i = np.clip(np.searchsorted(ch, q), 1, len(ch) - 1)
    pick = np.where(np.abs(q - ch[i - 1]) <= np.abs(q - ch[i]), i - 1, i)
    return d[pick]


# ------------------------------------------------------------- the delay model

def pixel_delay_and_cap(w, points, thresholds_mV=THRESHOLDS_MV):
    """w: (nev, NT, npix) waveforms in mV -> (d, cap), each (nev, npix).

    d   is the LUT delay at the pixel's highest reached threshold (0 if it fires
        at none).
    cap is the highest level still reachable inside the 12.5 ns window.
    """
    qin = w.max(axis=1) / CvG                       # peak, not the 20 ns plateau
    d = np.zeros(qin.shape)
    t_fire = []
    for (ch, dl), th_mv in zip(points, thresholds_mV):
        above = w >= th_mv
        reaches = above.any(axis=1)
        dk = nearest_row(ch, dl, qin)
        d = np.where(reaches, dk, d)                # later k overwrites -> d_kmax
        # argmax on a boolean gives the first True, i.e. the crossing slice.
        t_k = np.where(reaches, np.argmax(above, axis=1) * DT, np.inf)
        t_fire.append(t_k + dk)

    cap = np.zeros(qin.shape, dtype=np.int8)
    for k in range(len(thresholds_mV)):             # a level counts only if every
        cap = np.where((t_fire[k] <= WINDOW) & (cap == k), k + 1, cap)   # lower one
    return d, cap                                                        # also made it


def build_levels(w, d, cap, shift, thresholds_mV=THRESHOLDS_MV):
    """-> levels (nev, npix, 2) for the 2 ns and 5 ns channels, shifted by `shift` ns."""
    out = []
    for T in SAMPLE_TIMES_NS:
        t = T + shift - d
        i = np.clip(np.rint(t / DT).astype(np.int64), 0, NT - 1)
        # t <= 0 means the sample now lands before the trace starts: read 0, not w[0].
        mv = np.where(t > 0, np.take_along_axis(w, i[:, None, :], axis=1)[:, 0, :], 0.0)
        lv = np.minimum(np.digitize(mv, thresholds_mV), cap)
        out.append(lv)
    return np.stack(out, -1).astype(np.float32)


# ------------------------------------------------------------------- example

if __name__ == '__main__':
    import sys
    lut = sys.argv[1] if len(sys.argv) > 1 else 'VIZARD_ADC_LUT_PixB_27c_global.csv'
    cols, points = load_lut(lut)
    print(f'LUT columns used: {cols} e-   for thresholds {THRESHOLDS_MV} mV')

    # Toy waveforms: rising ramps to a few different peak charges, 16 pixels.
    rng = np.random.default_rng(0)
    peak_e = rng.uniform(200, 4000, size=(8, 16))
    ramp = np.clip((np.arange(NT) * DT - 1.0) / 3.0, 0, 1)
    w = (peak_e[:, None, :] * CvG) * ramp[None, :, None]

    d, cap = pixel_delay_and_cap(w, points)
    for shift in (0.0, 1.6, 3.2):
        lv = build_levels(w, d, cap, shift)
        occ = (lv > 0).mean() * 100
        print(f'  shift {shift:4.1f} ns -> levels occupancy {occ:5.1f}%  '
              f'(2 ns ch {(lv[..., 0] > 0).mean() * 100:5.1f}%, '
              f'5 ns ch {(lv[..., 1] > 0).mean() * 100:5.1f}%)')
    fired = d > 0
    print(f'  delays on fired pixels: min {d[fired].min():.3f}  '
          f'median {np.median(d[fired]):.3f}  max {d[fired].max():.3f} ns')
