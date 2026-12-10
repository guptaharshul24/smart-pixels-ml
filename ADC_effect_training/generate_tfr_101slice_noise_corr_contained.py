"""Undelayed 101-slice TFRecords: the FULL time axis the source parquet holds.

Sibling of generate_tfr_71slice_noise_corr_contained.py, which differs only in
N_SLICES and the output directory. Everything else -- the noise model, rho, the
contained-cluster selection, the label list, the batch size -- is identical, so
the two sets differ in exactly one variable and results can be compared.

Why 101: each source parquet row carries 16 x 16 x 101 = 25,856 waveform columns,
i.e. the simulation already stores 101 slices (20.2 ns at 200 ps). The 71-slice
set took `use_time_stamps=range(71)`, the first 14.2 ns, and threw the rest away.
Nothing new is simulated here; the remaining 30 slices are read back.

What changes for the model. The 12.5 ns auto-zero window still ends at slice 62
(N_WINDOW in models/DelayLUT.py is derived from WINDOW_NS / DT, not from the
trace length), so with 71 slices 8 lay outside the window and with 101 slices
38 do. The router may still SELECT them; WindowMaxLayer only caps their
digitized level. Whether that is the intended freedom is a physics decision --
see the note in the router71 README -- and it is the one thing this set changes
about what the router can do.

Usage:
  nohup python generate_tfr_101slice_noise_corr_contained.py \
      > generate_tfr_101slice_noise_corr_contained.out 2>&1 &

Expect roughly 18-19 GB (the 71-slice set is 13 GB) and a few hours.

--- original header follows ---

Undelayed 71-slice TFRecords, the input for the SoftRouter + in-loop-delay training.

Why 71 slices: the router learns WHICH two slices to read, so it needs the time
axis the 2ns/5ns sets threw away. 71 x 200 ps = 14.2 ns, which covers the 12.5 ns
auto-zero window (slice 63) with margin. Slices past the window are not useless --
a sample taken there still reads a waveform value, it is only the LEVEL that the
window caps -- so the margin is kept deliberately.

Why undelayed: the comparator delay is applied inside the training loop, refreshed
each epoch from the thresholds as they are learned, so it must NOT be baked in here.
This set is the raw mV input that the delay shift is applied to.

max_workers = 1 deliberately. OptimizedDataGenerator_v3 collects per-file results
with as_completed() (v3:304, completion order) and then builds file_offsets by
iterating them in that order, while self.files is in submission order. With more
than one worker the row counts land on the wrong files and tail rows are silently
dropped. Every other generate_tfr_*.py in this repo passes max_workers=2 and is
affected; this one is not.

Correlated noise, with rho for ADJACENT slices, not the 2ns/5ns value. The noise
is a first-order Markov process in time, rho = exp(-dt/tau) with tau = 2.894 ns
from the 55 MHz CSA bandwidth. Our slices are 0.2 ns apart, so rho = 0.9332.

That choice is what makes the router honest. Because the chain is Markov, any
pair the router eventually selects inherits the correct correlation for its own
separation: a 15-slice gap gives 0.9332^15 = 0.3546, exactly the value the
existing 2ns/5ns set uses. Reusing that 0.3546 for adjacent slices instead would
give a 15-slice-apart pair rho = 1.8e-07, i.e. independent noise, and nothing
downstream would look wrong.

Usage:
  nohup python generate_tfr_71slice_noise_corr_contained.py \
      > generate_tfr_71slice_noise_corr_contained.out 2>&1 &
"""
import tensorflow_probability as tfp  # noqa: F401  (must precede qkeras import)
from qkeras import *  # noqa: F401,F403

import os
import sys
import time
import multiprocessing

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from DG.OptimizedDataGenerator_v3 import OptimizedDataGenerator

dataset_base_dir = ('/home/harshul-cern/work/projects/SmartPixML/'
                    'dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/'
                    'shuffled_3d')

N_SLICES = 101

# --- ADC/CSA noise model, same physics as generate_tfr_noise_corr_contained_2ns5ns.py,
# --- but rho recomputed for the ACTUAL spacing of these slices (0.2 ns, not 3 ns).
ENC = 80.0                        # e- RMS, input-referred
CvG = 58e-6                       # V/e-
NOISE_MU = 0.0
NOISE_SIGMA = CvG * ENC * 1000    # mV
fc = 55e6                         # CSA bandwidth from simulation, Hz
tau = 1 / (2 * np.pi * fc)        # first-order time constant
DT_SLICE = 0.2e-9                 # consecutive slices
NOISE_RHO = np.exp(-DT_SLICE / tau)
NOISE = [NOISE_MU, NOISE_SIGMA, NOISE_RHO]

print(f"NOISE_SIGMA={NOISE_SIGMA:.4f} mV, NOISE_RHO={NOISE_RHO:.4f} "
      f"(tau={tau*1e9:.3f} ns, dt={DT_SLICE*1e9:.1f} ns)")
print(f"  a 15-slice (3 ns) pair therefore sees rho = {NOISE_RHO**15:.4f}, "
      "matching the 2ns/5ns set")

tfrecords_base_dir = os.path.join(dataset_base_dir, "TFR_files_101slice_noise_corr_contained")
dataset_train_dir = os.path.join(dataset_base_dir, "contained", "train")
dataset_test_dir = os.path.join(dataset_base_dir, "contained", "test")
tfrecords_dir_train = os.path.join(tfrecords_base_dir, "TFR_train")
tfrecords_dir_val = os.path.join(tfrecords_base_dir, "TFR_val")

COMMON = dict(
    file_type="parquet",
    data_format="3D",
    to_standardize=False,
    select_contained=True,
    noise=NOISE,
    min_threshold=None,
    max_threshold=None,
    labels_list=['x-midplane', 'y-midplane', 'cotAlpha', 'cotBeta'],
    input_shape=(N_SLICES, 16, 16),
    transpose=(0, 2, 3, 1),          # -> (batch, 16, 16, 101)
    shuffle=False,
    use_time_stamps=list(range(N_SLICES)),
    max_workers=1,                   # see module docstring
)


def main():
    os.makedirs(tfrecords_dir_train, exist_ok=True)
    os.makedirs(tfrecords_dir_val, exist_ok=True)

    for d in (tfrecords_dir_train, tfrecords_dir_val):
        existing = [f for f in os.listdir(d) if f.endswith('.tfrecord')]
        if existing:
            raise SystemExit(f'{d} already holds {len(existing)} tfrecord(s); '
                             'move them aside before regenerating')

    batch_size = 5000

    t0 = time.time()
    OptimizedDataGenerator(
        dataset_base_dir=dataset_test_dir,
        batch_size=batch_size,
        file_count=len(os.listdir(dataset_test_dir)),
        files_from_end=True,
        tfrecords_dir=tfrecords_dir_val,
        **COMMON,
    )
    print("--- Validation generator %.1f s ---" % (time.time() - t0))

    t0 = time.time()
    OptimizedDataGenerator(
        dataset_base_dir=dataset_train_dir,
        batch_size=batch_size,
        file_count=len(os.listdir(dataset_train_dir)),
        files_from_end=False,
        tfrecords_dir=tfrecords_dir_train,
        **COMMON,
    )
    print("--- Training generator %.1f s ---" % (time.time() - t0))

    print(f"\nwrote to {tfrecords_base_dir}")
    print("labels_scale is auto-computed per set and lands in metadata.json; "
          "pin it when comparing against the 2ns/5ns results.")


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()
