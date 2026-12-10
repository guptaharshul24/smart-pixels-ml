# %%
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import layers
import keras
from keras.layers import *
# NOTE (2026-09-03): `from qkeras import *` was removed here -- it was dead
# weight, this is a pure ViT (SoftQuantizeLayer + MultiHeadAttention/Dense)
# and uses no QKeras symbol. Removing it is hygiene only, NOT the fix for the
# Keras-runtime mismatch that broke this script: qkeras still arrives
# transitively via DG/OptimizedDataGenerator_v3.py (which genuinely needs it),
# and importing it sets TF_USE_LEGACY_KERAS=1 as a side effect. The actual fix
# lives in models/mdmm.py, which now follows tf.keras's own resolution instead
# of re-reading that env var at import time -- see its module docstring for
# the full explanation. This script runs on Keras 3, the same runtime
# campaign 4 (2026-07-13..15) actually used, so reruns stay comparable.

from keras.callbacks import CSVLogger

import os
import sys
import random
import json
import glob
import re
from datetime import datetime
import logging
import csv
import time
import numpy as np # Added for seeding

# DG/losses/models live at the repo root, one level up from this ADC_effect_training/ dir
_repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, _repo_root)

import utils
# Without this, TF grabs a large upfront chunk of GPU memory (not on-demand) on first use --
# fine in isolation, but on this shared 5GB MIG slice it races with a just-killed process's
# not-yet-fully-reclaimed allocation, causing a same-process-restart OOM (observed 2026-06-29).
utils.check_GPU()

# --- LOGGING CONFIGURATION ---
# One log file PER SEED. A fixed filename was fine while runs were serial, but
# four concurrent trainers appending to one file interleave their lines and the
# per-run diagnosis is gone. The seed is read straight from argv because logging
# is configured at import, before argparse runs in __main__.
def _seed_from_argv():
    try:
        return sys.argv[sys.argv.index('--seed') + 1]
    except (ValueError, IndexError):
        return 'noseed'

_LOG_NAME = f"runLOG_softrouter_mdmm_seed{_seed_from_argv()}.txt"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(_LOG_NAME),
        logging.StreamHandler()
    ]
)
logging.info("--- Script Execution Started (71-slice corr noise + contained + SoftRouter slice discovery + in-loop comparator delay + MDMM) ---")

pi = 3.14159265359
maxval=1e9
minval=1e-9

# %%
from DG.OptimizedDataGenerator_v3 import OptimizedDataGenerator
from losses.conditional_nll import custom_loss_v2 as custom_loss
from models.SoftQuantizeLayer import SoftQuantizeLayer
from models.AnnealingScheduler import AnnealingScheduler
from models.mdmm import MDMM, MinStdConstraint, MinMadConstraint, MinCorrConstraint
# Attempt 2. Two changes from attempt 1, both with direct evidence behind them:
#
#   router: SimpleRouterLayer -> PairLatticeRouterLayer. SimpleRouter's pair
#   distribution is rank-1, p({a,b}) ~ exp(th_a + th_b), so it cannot prefer a
#   wide pair without inflating every pair sharing a slice with it, and it
#   cannot slide a joint preference along time. Attempt 1 spent 7,089 of 7,313
#   epochs on [67,70] and [69,70], adjacent pairs on the plateau. The
#   collaborator's controlled comparison (same warm start, only the search
#   mechanism varied) had pair-lattice at -41,710 and the bandit at -41,023
#   both escaping, while the two-router arm stayed adjacent at -35,791.
#
#   loss: custom_loss -> custom_loss_v2. Ours floors the diagonal with
#   max(x,0)+minval and clips the likelihood, which creates an exactly-zero
#   gradient region; three of five cold seeds pinned there at 1024*-log(1e-9).
#   v2 uses minval+softplus(p) and no clip.
#
# NOTE: v2 numbers are NOT comparable with the clip-dialect ledger (our Stage
# 1-4 results), and a v2 checkpoint must not be scored under the relu mapping
# without retraining.
from models.PairLatticeRouterLayer import PairLatticeRouterLayer
from models.DelayLUT import (DelayCurves, DelayShiftLayer, WindowMaxLayer,
                             DelayRefreshCallback, N_WINDOW, DELAY_STATUSES)

# %%
# Transformer model (identical architecture to train_loop_rnd_thr_noise_corr_contained.py)
class PatchExtractor(layers.Layer):
  """Extract 2D patches from images."""
  def __init__(self, patch_size=(3,7)):
    super().__init__()
    self.patch_size = patch_size

  def call(self, images):
    patch_h, patch_w = self.patch_size
    batch_size = tf.shape(images)[0]
    patches = tf.image.extract_patches(
        images=images,
        sizes=(1, patch_h, patch_w, 1),
        strides=(1, patch_h, patch_w, 1),
        rates=(1,1,1,1),
        padding='VALID'
    )
    patch_dims = tf.shape(patches)[-1]
    patches = tf.reshape(
        patches,
        [batch_size, -1, patch_dims]
    )
    return patches

class PatchEncoder(layers.Layer):
  """Linear embedding + learnable positional encoding."""
  def __init__(self, num_patches, embed_dim):
    super().__init__()
    self.num_patches = num_patches
    self.projection  = layers.Dense(embed_dim)
    self.pos_embed   = tf.Variable(
        initial_value=tf.zeros((1,num_patches,embed_dim)),
        trainable=True,
        name="pos_embedding"
    )

  def call(self, patch_batch):
    projected = self.projection(patch_batch)
    return projected + self.pos_embed

def transformer_encoder(inputs,
                        head_size,
                        num_heads,
                        ff_dim,
                        dropout=0.1):
  x = layers.LayerNormalization(epsilon=1e-6)(inputs)
  x = layers.MultiHeadAttention(num_heads=num_heads,
                                key_dim=head_size,
                                dropout=dropout)(x, x)
  x = layers.Dropout(dropout)(x)
  res = x + inputs

  x = layers.LayerNormalization(epsilon=1e-6)(res)
  x = layers.Dense(ff_dim, activation="relu")(x)
  x = layers.Dropout(dropout)(x)
  x = layers.Dense(inputs.shape[-1], activation="linear")(x)
  x = layers.Dropout(dropout)(x)

  return x + res

def sample_thresholds(seed, low, high, num_thresholds):
    rng = np.random.default_rng(seed)
    vals = rng.uniform(low=low, high=high, size=num_thresholds)
    return sorted(vals.tolist())

def create_vit_model(input_shape=(16,16,71),
                     patch_size=(3,7),
                     embed_dim=64,
                     num_heads=4,
                     ff_dim=128,
                     num_layers=4,
                     dropout=0.1,
                     final_outputs=14,
                     head_dims=(64,),
                     initial_thresholds=None,
                     threshold_offset=80,
                     delay_curves=None,
                     router_seed=None,
                     smooth_logits=False):
  inp = layers.Input(shape=input_shape, name="raw_input")

  # Comparator time-walk, applied to the WAVEFORM rather than to the sampling:
  # the delay is per pixel while the router picks one pair of readout times for
  # the whole array, so it cannot live at the sampling step.
  # delay_curves=None is the NO-DELAY control arm (SOFTROUTER_NO_DELAY=1): the
  # waveform reaches the router unshifted. It exists because DelayShiftLayer
  # zeroes each pixel's first round(d/0.2ns) slices, which is 8 slices even for
  # a 16,000 e- pixel and 39-43 for a near-threshold one, so the early slices
  # the router ought to be choosing between contain nothing. This arm asks
  # whether the router behaves when they are not blanked.
  xs = (inp if delay_curves is None
        else DelayShiftLayer(delay_curves, name="delay_shift")(inp))

  # The router learns WHICH two slices the chip reads; the quantizer learns the
  # thresholds. Both are offline tools -- only their numbers cross to the ASIC.
  # smooth_logits adds a non-trainable `smooth_sigma` weight, so a checkpoint
  # written with it CANNOT be loaded by a model built without it (and vice
  # versa). That is why turning it on requires a fresh campaign directory.
  routed = PairLatticeRouterLayer(num_slots=2, seed=router_seed,
                                  smooth_logits=smooth_logits,
                                  name="soft_router")(xs)

  # Peak inside the 12.5 ns auto-zero window, on the shifted trace: digitized
  # with the SAME thresholds it becomes the level cap, so a crossing that lands
  # outside the window cannot register.
  win = WindowMaxLayer(name="window_max")(xs)

  quantizer = SoftQuantizeLayer(
      n_bits=2,
      initial_levels=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
      threshold_offset=threshold_offset,
      initial_thresholds=initial_thresholds,
      trainable_levels=False,
      trainable_thresholds=True,
      initial_k=1.0,
      trainable_k=True,
      name="soft_quantizer_output"
  )
  levels = quantizer(routed)                       # (B,16,16,2)
  cap    = quantizer(win)                          # (B,16,16,1), broadcasts
  q_out  = layers.Lambda(lambda t: tf.minimum(t[0], t[1]),
                         name="window_cap")([levels, cap])
  patches = PatchExtractor(patch_size=patch_size)(q_out)
  H, W = input_shape[0], input_shape[1]
  ph, pw  = patch_size
  num_patches = (H // ph) * (W // pw)
  encoded_patches = PatchEncoder(num_patches, embed_dim)(patches)
  x = encoded_patches
  for _ in range(num_layers):
    x = transformer_encoder(x,
                            head_size=embed_dim,
                            num_heads=num_heads,
                            ff_dim=ff_dim,
                            dropout=dropout)
  x = layers.LayerNormalization(epsilon=1e-6)(x)
  x = layers.Flatten()(x)
  # Regression head. (64,) is the legacy single-bottleneck head we have used
  # since Stage 1: Flatten(1280) -> Dense(64) -> Dense(14), one matrix holding
  # ~20% of the parameters and shared by all 14 Gaussian parameters.
  # (256,128,64) is the DEEP head (the collaborator's ViT_MaxDeep, option O17),
  # used by every arm of the cold-start campaign that found (10,21). His measure-
  # ment on frozen [11,26]: only ~1 seed in 5 reaches the deep NLL basin with the
  # shallow head. Same trunk either way -- this is the funnel only.
  for w in head_dims:
    x = layers.Dense(w, activation='relu')(x)
  outputs = layers.Dense(final_outputs, activation='linear')(x)
  model = keras.Model(inputs=inp, outputs=outputs)

  return model

# %%
# Dataset and TFRecord paths -- correlated-noise TFRecords built from the contained-cluster
# (original_atEdge==False) parquet pool, time slices 2ns (index 10) and 5ns (index 25)
logging.info("--- DATASET CONFIGURATION ---")
dataset_base_dir = '/home/harshul-cern/work/projects/SmartPixML/dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/shuffled_3d'

logging.info(f"Dataset base directory: {dataset_base_dir}")

# SOFTROUTER_N_SLICES selects the time axis: 71 (14.2 ns, the original set) or
# 101 (20.2 ns, the full axis the source parquet holds). It picks the TFRecord
# directory, the model's input shape and the campaign tag together, so the three
# can never disagree -- a model built for 71 slices fed 101-slice records fails
# deep inside the first batch with an unhelpful shape error.
# The 12.5 ns auto-zero window stays at slice 62 either way (N_WINDOW is derived
# from WINDOW_NS / DT in models/DelayLUT.py), so going to 101 slices hands the
# router 38 selectable slices outside the window instead of 8.
N_SLICES = int(os.environ.get('SOFTROUTER_N_SLICES', 71))
if N_SLICES not in (71, 101):
    raise SystemExit(f"SOFTROUTER_N_SLICES={N_SLICES}: only 71 and 101 have TFRecords built")
tfrecords_base_dir = os.path.join(dataset_base_dir,
                                  f"TFR_files_{N_SLICES}slice_noise_corr_contained")
tfrecords_dir_train = os.path.join(tfrecords_base_dir, "TFR_train")
tfrecords_dir_val   = os.path.join(tfrecords_base_dir, "TFR_val")

logging.info(f"Training TFRecords directory: {tfrecords_dir_train}")
logging.info(f"Validation TFRecords directory: {tfrecords_dir_val}")

os.makedirs(tfrecords_dir_train, exist_ok=True)
os.makedirs(tfrecords_dir_val, exist_ok=True)

# %%
# --- REGRESSION HEAD ---
# (64,) = the shallow head run 1 used (seed 83679653, fp 77c719b8).
# (256,128,64) = the deep head, matching the collaborator's ViT_MaxDeep, which
# every arm of his cold-start campaign used. Switching it also switches the
# campaign directory below, so the two head variants never share a journal and a
# median-threshold file cannot be computed across them by accident.
HEAD_DIMS = (256, 128, 64)
HEAD_TAG = "" if tuple(HEAD_DIMS) == (64,) else "_vitd"

# --- TRANSFORMER DROPOUT ---
# 0.1 for the first two campaigns; 0.2 from the per-batch-delay campaign on.
# Rationale and its limits, from the _vitd campaign's own numbers: seed 8dd89ac2
# overfit in the textbook way (train -24,358 -> -36,252 while val -22,913 ->
# -17,052, gap 1,445 -> 19,200). The other two seeds did NOT: their train AND
# val losses jumped together by ~40,000 in the ~150 epochs around the router's
# collapse onto an adjacent pair (gap at the blowup epoch was NEGATIVE, -406 and
# -384), which is an input that stopped carrying information, not a
# generalization failure. More dropout addresses the first mode and the
# memorization that follows the second; it does not address the collapse itself.
# SOFTROUTER_NO_DELAY=1 removes the comparator time-walk entirely (control arm).
NO_DELAY = os.environ.get('SOFTROUTER_NO_DELAY', '0') == '1'
# 0.1 for the archived _vitd campaign, 0.2 for _perbatch_do02. The no-delay
# control goes back to 0.1 so it differs from the archived campaign in exactly
# one thing: the delay layer.
DROPOUT = 0.1 if NO_DELAY else 0.2

# --- reference-parity settings (collaborator review, 2026-12-01) -----------
# ANNEAL_EPOCHS: the quantizer's k goes 1 -> 67 over this many epochs and is
# then HELD at 67, instead of being stretched across the whole fit. His reason:
# "for 10K epochs the k should not be varied from 1 to 67 for the whole
# duration (this will cause the thresholds to vary a lot) ... without this the
# thresholds never settle, as the sigmoids are too smooth compared to the hard
# boundaries." Our campaigns stretched it over all 10,000 epochs, so k was
# still ~34 at epoch 5,000 while the router was committing.
ANNEAL_EPOCHS = int(os.environ.get('SOFTROUTER_ANNEAL_EPOCHS', 1000))

# SMOOTH_SIGMA0 > 0 turns on the router's Gaussian kernel in PAIR space: sigma
# falls sigma0 -> 0 on a cosine over SMOOTH_EPOCHS and is then held at exactly
# 0, so the run finishes as a plain PairLattice router. The point is that the
# router must not commit while a cold head's reward signal is still noise.
# 0 keeps it off, which is what every campaign before this one did.
SMOOTH_SIGMA0 = float(os.environ.get('SOFTROUTER_SMOOTH_SIGMA0', 4.0))
SMOOTH_EPOCHS = int(os.environ.get('SOFTROUTER_SMOOTH_EPOCHS', 3000))
# Appended to the campaign tag so the dropout value can never be inferred wrong
# from a directory name, and so this campaign cannot share a journal with the
# 0.1 runs (median thresholds must not be taken across both).
CAMPAIGN_TAG = ("_vitd_nodelay" if NO_DELAY
                else f"{HEAD_TAG}_perbatch_do{str(DROPOUT).replace('.', '')}")
# A 101-slice campaign never shares a directory (or a median-threshold file)
# with a 71-slice one: the readout indices mean different times only in the
# sense that there are more of them, but a median taken across both would mix
# two different search spaces.
# Smoothing changes the layer's weight set, so its checkpoints are not
# interchangeable with a campaign run without it. Separate directory, always.
if SMOOTH_SIGMA0 > 0:
    CAMPAIGN_TAG += "_o21parity"
if N_SLICES != 71:
    CAMPAIGN_TAG += f"_{N_SLICES}sl"

# %%
# --- RUN COUNT, RESUMABILITY, AND STUCK-RUN HANDLING ---
# SOFTROUTER_EPOCHS exists so the concurrency benchmark can run the REAL training
# path for a handful of epochs instead of a reimplementation of it: same model,
# data, batch, loss, MDMM and callbacks, only shorter. Production runs leave it
# unset. SOFTROUTER_MODELS_DIR likewise sends the benchmark's output to a scratch
# directory so it never touches the campaign journal.
EPOCHS = int(os.environ.get('SOFTROUTER_EPOCHS', 10000))
TARGET_RUNS = 5
# No fixed seed pool: the orchestrator draws each run's seed from OS entropy and
# every seed is journaled to the JSONL at run START (status="started"), so the
# JSONL alone is sufficient to resume/audit the campaign. Individual runs stay
# reproducible because fingerprint/init-thresholds derive deterministically from
# the seed.
TIME_STAMPS = [10, 25]   # 2ns and 5ns (0.2 ns/index; index 10 = 2ns, index 25 = 5ns)
# 1e5 is the CLIPPED-loss plateau number (val 99,113) and is wrong for loss v2,
# which is unbounded: a legitimate excursion trips it and the run is killed and
# then journalled as healthy. The reference sets it huge for v2 runs
# (SMARTPIX_ABORT_THR=1e12) and relies on the non-finite path, which still
# protects against NaN. Our _perbatch campaign lost runs at 525-4,370 epochs to
# this. Default now matches the reference.
STUCK_THRESHOLD = float(os.environ.get('SOFTROUTER_ABORT_THR', 1e12))
STUCK_PATIENCE = 20
ESCAPE_BELOW = 5e4

# --- MDMM output-spread constraints ---
# All 5 plain 1ns6ns runs collapsed to constant angle predictions (predicted std
# ~0.0004 vs true std ~0.53 for cotA). Constrain std(pred) >= 0.8 * true std for
# each regressed parameter (normalized units, true stds measured on TFR_val:
# x 0.4495, y 0.4495, cotA 0.5316, cotB 0.4484). One Lagrange multiplier per
# parameter; x/y start satisfied so their lambdas stay ~0.
# Scale sized against the NLL magnitude (~26k): at scale 1.0 the constraint was
# ~25x too weak -- the scale1 campaign (archived as *_mdmm_scale1) showed lambda
# ratcheting all 5000 epochs (Nadam caps ascent at ~lr/step) while cotA stayed
# collapsed and cotB crept up far too slowly. At 1e4 the damping term is ~3% of
# the NLL at full violation and each unit of lambda is worth 1e4, so effective
# pressure reaches NLL scale within tens of epochs (while k is still soft).
MDMM_SCALE = 1e4
MDMM_DAMPING = 1.0
# GPU UPGRADE (2026-07-13): was capped at 128 because the deterministic second
# forward pass (needed for the constraint) OOM'd at full batch (5000) on the old
# 1g.5gb MIG slice (1/7 compute, 5GB) -- that pass allocates ~3.4-4.7GB on top of
# the ~3.2GB primary training pass, more than the 5GB slice had free. Now running
# on a 7g.40gb slice (full GPU, all 7/7 compute + 40GB), so use the FULL batch:
# exact correlation per epoch instead of a 128-sample estimate, no OOM risk.
MDMM_CONSTRAINT_SAMPLES = None  # None = use the full batch (no subsampling)
# superseded -- std is outlier-gameable: run 438bcf1c kept ~99.7% of predictions
# at the collapsed constant and inflated batch std past target with ~0.3% extreme
# outliers (std is quadratically outlier-sensitive):
# MDMM_MIN_STD = {"x": 0.36, "y": 0.36, "cotA": 0.43, "cotB": 0.36}
# MAD targets = 0.8 * true mean-absolute-deviation of the normalized labels
# (true MADs on TFR_val: x 0.384, y 0.386, cotA 0.458, cotB 0.384). MAD is only
# linearly outlier-sensitive, so the BULK of predictions must spread
# (collaborator-suggested metric, wrapped in the MDMM lambda machinery).
# superseded -- MAD forced dispersion but achieved ~0 correlation with truth on
# both completed MAD-1e4 runs (eabfe9f3, 4c28f1e8: cotA/cotB corr 0.0004/-0.014
# and -0.0006/0.006 respectively, statistically identical to the fully collapsed
# baseline's 0.002/-0.013). An outlier tail can buy dispersion without any
# truth-dependence -- see MinMadConstraint docstring.
# MDMM_MIN_MAD = {"x": 0.31, "y": 0.31, "cotA": 0.37, "cotB": 0.31}
# Truth-aware floor: Pearson corr(pred, true) >= 0.5 per parameter. Healthy runs
# sit at 0.98-0.996 on angles and ~0.99 on x/y (measured on the non-MDMM healthy
# run a43ed7b9), so 0.5 only has to evict the model from zero-correlation
# collapse -- it forbids every cheat seen so far (constant, outlier-salted,
# spread-but-uncorrelated) since none of them can fake correlation with the label.
MDMM_MIN_CORR = {"x": 0.5, "y": 0.5, "cotA": 0.5, "cotB": 0.5}
MDMM_OUTPUT_COLUMNS = {"x": 0, "y": 2, "cotA": 4, "cotB": 6}
MDMM_LABEL_COLUMNS = {"x": 0, "y": 1, "cotA": 2, "cotB": 3}

trained_models_dir = os.environ.get(
    'SOFTROUTER_MODELS_DIR',
    os.path.join(dataset_base_dir, f"trained_models_softrouter_mdmm{CAMPAIGN_TAG}"))
os.makedirs(trained_models_dir, exist_ok=True)
threshold_runs_path = os.path.join(trained_models_dir, "router71_delay_runs.jsonl")
median_thresholds_path = os.path.join(trained_models_dir, "median_thresholds_router71_delay.json")


def load_events():
    if not os.path.exists(threshold_runs_path):
        return []
    return [json.loads(l) for l in open(threshold_runs_path) if l.strip()]


def append_event(rec):
    # Exclusive lock: with four trainers in the campaign, several of them append
    # records of a few hundred bytes to this one file. O_APPEND is atomic only up
    # to the pipe-buffer size and not guaranteed for ordinary files, so without
    # the lock two records can interleave and tear a JSON line -- which is the
    # campaign's whole audit trail. flock is advisory, so it works only because
    # every writer goes through this function.
    import fcntl
    with open(threshold_runs_path, "a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_collected():
    # completed runs only (records without a status field are legacy = completed)
    return [r for r in load_events() if r.get("status", "completed") == "completed"]


def running_median():
    rows = [r for r in load_collected() if not r.get("stuck", False)]
    if not rows:
        return None, 0
    arr = np.array([r["final_thresholds"] for r in rows])
    return np.median(arr, axis=0).tolist(), len(rows)


# %%
class SoftQuantizeLoggerCallback(tf.keras.callbacks.Callback):
    def __init__(self, log_filepath, layer_name="soft_quantizer_output"):
        super().__init__()
        self.log_filepath = log_filepath
        self.layer_name = layer_name
        self.header_written = False

    def on_train_begin(self, logs=None):
        os.makedirs(os.path.dirname(self.log_filepath), exist_ok=True)
        # Resuming a run: file already has a header+rows from before the interruption --
        # don't let on_epoch_end's header_written check re-open (and truncate) it.
        if os.path.exists(self.log_filepath) and os.path.getsize(self.log_filepath) > 0:
            self.header_written = True

    def on_epoch_end(self, epoch, logs=None):
        try:
            layer = self.model.get_layer(self.layer_name)
        except ValueError:
            logging.warning(f"Layer '{self.layer_name}' not found; skipping log.")
            return
        if not hasattr(layer, "num_levels"):
            logging.warning(f"Layer '{self.layer_name}' is not SoftQuantizeLayer; skipping log.")
            return

        num_levels = layer.num_levels
        num_thresholds = num_levels - 1

        k_val = float(layer.k.numpy().item())
        levels = list(layer.levels.numpy())
        thresholds = list(layer.thresholds.numpy())

        if not self.header_written:
            header = (
                ["epoch", "k"] +
                [f"level_{i}" for i in range(num_levels)] +
                [f"threshold_{i}" for i in range(num_thresholds)]
            )
            with open(self.log_filepath, "w", newline="") as f:
                csv.writer(f).writerow(header)
            self.header_written = True

        row = (
            [epoch, k_val] +
            levels +
            thresholds
        )
        with open(self.log_filepath, "a", newline="") as f:
            csv.writer(f).writerow(row)

class MDMMStateLoggerCallback(tf.keras.callbacks.Callback):
    """Per-epoch log of each constraint's lambda and the predicted output spreads
    (computed on one cached validation batch) -- shows the constraints engaging
    (lambda rising while collapsed) and releasing (infeasibility -> 0)."""
    def __init__(self, log_filepath, constraints, sample_inputs, sample_labels, inner_model):
        super().__init__()
        self.log_filepath = log_filepath
        self.constraints = constraints
        self.sample_inputs = sample_inputs
        self.sample_labels = sample_labels
        self.inner_model = inner_model
        self.header_written = False

    def on_train_begin(self, logs=None):
        os.makedirs(os.path.dirname(self.log_filepath), exist_ok=True)
        if os.path.exists(self.log_filepath) and os.path.getsize(self.log_filepath) > 0:
            self.header_written = True

    def on_epoch_end(self, epoch, logs=None):
        preds = self.inner_model(self.sample_inputs, training=False).numpy()
        stds = {name: float(preds[:, col].std())
                for name, col in MDMM_OUTPUT_COLUMNS.items()}
        # std kept as an outlier-salting diagnostic (see MinMadConstraint/MinStdConstraint
        # docstrings): a healthy correlated prediction has std close to the true std, so
        # std blowing up relative to the label's true spread flags a gaming attempt again.
        # corr is the constrained metric now.
        corrs = {}
        for name, col in MDMM_OUTPUT_COLUMNS.items():
            p_col = preds[:, col]
            t_col = self.sample_labels[:, MDMM_LABEL_COLUMNS[name]]
            denom = p_col.std() * t_col.std() + 1e-6
            corrs[name] = float(np.mean((p_col - p_col.mean()) * (t_col - t_col.mean())) / denom)
        lmbdas = {c.name: float(c.lmbda.numpy()) for c in self.constraints}

        if not self.header_written:
            header = (["epoch"] +
                      [f"lmbda_{n}" for n in lmbdas] +
                      [f"pred_std_{n}" for n in stds] +
                      [f"pred_corr_{n}" for n in corrs])
            with open(self.log_filepath, "w", newline="") as f:
                csv.writer(f).writerow(header)
            self.header_written = True

        with open(self.log_filepath, "a", newline="") as f:
            csv.writer(f).writerow([epoch] + list(lmbdas.values())
                                   + list(stds.values()) + list(corrs.values()))


class EpochTimer(tf.keras.callbacks.Callback):
    """Wall-clock seconds per epoch and the process's peak GPU memory.

    Exists because `nvidia-smi` returns [Insufficient Permissions] for both
    memory and utilization on this pod, so the only honest per-process memory
    figure comes from inside TF. `peak` is the high-water mark since the process
    started, which is what decides how many trainers fit on the card.

    Epoch time is measured at epoch END, so it covers training AND validation,
    not just the training steps.
    """

    def __init__(self, log_path):
        super().__init__()
        self.log_path = log_path
        self._t0 = None

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        dt = time.time() - self._t0
        peak_mb = cur_mb = float('nan')
        try:
            info = tf.config.experimental.get_memory_info('GPU:0')
            peak_mb = info['peak'] / 1024**2
            cur_mb = info['current'] / 1024**2
        except Exception:
            pass          # CPU-only or an older TF: timing is still worth having
        new = not os.path.exists(self.log_path)
        with open(self.log_path, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['epoch', 'seconds', 'gpu_current_mb', 'gpu_peak_mb', 'pid'])
            w.writerow([epoch, round(dt, 3), round(cur_mb, 1), round(peak_mb, 1), os.getpid()])


class OptimizerStateCheckpoint(tf.keras.callbacks.Callback):
    """Persist the Nadam moments and the MDMM multipliers alongside the weights.

    Adapted from the collaborator's OptimizerStateCheckpoint. His reason was the
    12 h queue cap on Gautschi, which chopped a run into ~8 chunks: eight cold
    Nadam restarts, each re-deriving its moment estimates over tens of steps with
    oversized updates in between. We have no wall-clock cap and run 10,000 epochs
    in one process, so for us this is crash insurance only -- with several
    unattended trainers running for days, one of them dying is a real prospect,
    and `model.load_weights` alone would bring it back with a cold optimizer AND
    reset Lagrange multipliers, which for MDMM means the constraint pressure
    built up over thousands of epochs is thrown away.

    tf.train.Checkpoint's restore is DEFERRED by design: the optimizer's slot
    variables do not exist until the first apply_gradients, and saved values are
    applied at the moment those variables are created. So the read is issued
    before fit() and no manual slot-building is needed.

    A failed write must never kill a run that is otherwise healthy, hence the
    bare except: the weights checkpoint is the one that matters.
    """

    def __init__(self, ckpt, path):
        super().__init__()
        self.ckpt = ckpt
        self.path = path

    def on_epoch_end(self, epoch, logs=None):
        try:
            self.ckpt.write(self.path)
        except Exception as e:
            logging.warning(f"[OptimizerStateCheckpoint] write failed: {e}")


class HoldAnnealingScheduler(AnnealingScheduler):
    """AnnealingScheduler with the k ramp pinned to a FIXED horizon, then held.

    The stock scheduler takes its horizon from `fit(epochs=...)`, so a
    10,000-epoch run spreads k: 1 -> 67 across all 10,000 and the quantizer is
    still half-soft (k ~ 34) at epoch 5,000, exactly while the router is
    choosing its pair. The collaborator's reason for pinning it:

        "for 10K epochs the k should not be varied from 1 to 67 for the whole
         duration (this will cause the thresholds to vary a lot) ... without
         this the thresholds never settle, as the sigmoids are too smooth
         compared to the hard boundaries"

    Clamping the epoch at `anneal_epochs` holds k at final_k afterwards rather
    than re-softening, and fixing the horizon means 'more epochs' is the only
    variable against a shorter run.
    """

    def __init__(self, *a, anneal_epochs=1000, **kw):
        super().__init__(*a, **kw)
        self.anneal_epochs = int(anneal_epochs)

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        # the parent sets this from fit(epochs=...); override it afterwards
        self.schedule_params['total_epochs'] = self.anneal_epochs

    def on_epoch_begin(self, epoch, logs=None):
        super().on_epoch_begin(min(epoch, self.anneal_epochs), logs)


class SmoothSigmaScheduler(tf.keras.callbacks.Callback):
    """Router pair-space blur width: sigma0 -> 0 on a cosine, then EXACTLY 0.

    Cosine rather than linear so the width falls quickly through the wide,
    uninformative region and lingers where the pair distribution is actually
    being resolved. The endpoint must be a true zero: at sigma = 1 a sharp
    solution is no longer expressible, so the anneal has to finish with epochs
    to spare and the run ends as a plain PairLattice router.

    Duck-typed on the layer's `smooth_sigma` weight, which only exists when the
    layer was built with smooth_logits=True.
    """

    def __init__(self, router, sigma0, epochs):
        super().__init__()
        self.r = router
        self.s0 = float(sigma0)
        self.T = int(epochs)

    def _sigma(self, ep):
        if ep >= self.T:
            return 0.0
        return 0.5 * self.s0 * (1.0 + np.cos(np.pi * ep / self.T))

    def on_epoch_begin(self, epoch, logs=None):
        self.r.smooth_sigma.assign([np.float32(self._sigma(epoch))])


class SliceThresholdLogger(tf.keras.callbacks.Callback):
    """delay_status_log.csv for the NO-DELAY arm.

    The no-delay model has no DelayRefreshCallback, so nothing would write the
    per-epoch record of thresholds and committed slices that every plotting
    script reads. This writes the SAME file with the SAME columns, with the
    status fractions all zero, so plot_vitd_slices.py and the rest work on this
    arm unchanged rather than needing a second code path.
    """

    def __init__(self, quantizer, router, log_path, verbose=1):
        super().__init__()
        self.q = quantizer
        self.router = router
        self.log_path = log_path
        self.verbose = verbose

    def on_epoch_begin(self, epoch, logs=None):
        import csv as _csv
        th = np.asarray(self.q.thresholds.numpy(), dtype=np.float64).ravel()
        idx = self.router.selected_indices()
        if self.verbose:
            print(f"[nodelay] epoch {epoch}: thr(mV)={np.round(th, 4).tolist()} "
                  f"slices={idx}", flush=True)
        new = not os.path.exists(self.log_path)
        with open(self.log_path, 'a', newline='') as f:
            w = _csv.writer(f)
            if new:
                w.writerow(['epoch'] + [f'thr{i}_mV' for i in range(len(th))]
                           + [f'slice{i}' for i in range(len(idx))]
                           + list(DELAY_STATUSES))
            w.writerow([epoch] + list(np.round(th, 6)) + list(idx)
                       + [0.0] * len(DELAY_STATUSES))


class AbortOnStuck(tf.keras.callbacks.Callback):
    """
    Stop training early if val_loss stays > `threshold` for `patience` consecutive epochs.
    """
    def __init__(self, threshold=1e5, patience=3):
        super().__init__()
        self.thr = threshold
        self.pat = patience
        self.bad = 0

    def on_epoch_end(self, epoch, logs=None):
        vloss = logs.get("val_loss", np.inf)
        if vloss > self.thr or not np.isfinite(vloss):
            self.bad += 1
            if self.bad >= self.pat:
                print(f"[AbortOnStuck] val_loss {vloss:.1f} ≥ {self.thr} "
                      f"for {self.pat} epochs — aborting run.")
                self.model.stop_training = True
        else:
            self.bad = 0


def main(seed, run_index):
    tf.random.set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    fingerprint = '%08x' % random.randrange(16**8)
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    logging.info(f"--- Starting new training run with SEED: {seed} ---")
    logging.info(f"Run Fingerprint: {fingerprint}")
    logging.info(f"Run Timestamp:   {timestamp}")

    num_thresholds = 3
    threshold_offset = 0.0
    sample_low, sample_high = 12.0, 160.0
    random_thresholds = sample_thresholds(seed, sample_low, sample_high, num_thresholds)

    # Delay curves: three charge->delay curves, one per threshold, rebuilt at the
    # start of every epoch from the thresholds as they stand. stop_gradient by
    # construction -- d is looked up, never learned.
    delay_curves = DelayCurves(n_thresholds=num_thresholds)
    init_status = delay_curves.refresh(random_thresholds)
    logging.info(f"Delay curves initialised at thresholds {random_thresholds}; "
                 f"status {init_status}")
    thr_low, thr_high = min(random_thresholds), max(random_thresholds)
    logging.info(f"Initial thresholds (random, sampled in [{sample_low}, {sample_high}]): {random_thresholds}")

    append_event({
        "status": "started",
        "run_index": run_index,
        "seed": seed,
        "fingerprint": fingerprint,
        "timestamp": timestamp,
        "init_thresholds": random_thresholds,
        "thr_low": thr_low,
        "thr_high": thr_high,
        "head_dims": list(HEAD_DIMS),
        "time_stamps": TIME_STAMPS,
        "mdmm": {
            "scale": MDMM_SCALE,
            "damping": MDMM_DAMPING,
            # "min_std": MDMM_MIN_STD,  # superseded by min_mad
            # "min_mad": MDMM_MIN_MAD,  # superseded by min_corr
            "min_corr": MDMM_MIN_CORR,
            "constraint_samples": MDMM_CONSTRAINT_SAMPLES,
        },
    })

    logging.info("Creating Vision Transformer (ViT) model...")
    model_params = {
        'input_shape': (16, 16, N_SLICES),
        'patch_size': (3,4),
        'embed_dim': 64,
        'num_heads': 4,
        'ff_dim': 128,
        'num_layers': 4,
        'dropout': DROPOUT,
        'final_outputs': 14,
        'head_dims': tuple(HEAD_DIMS),
        'initial_thresholds': random_thresholds,
        'threshold_offset': threshold_offset,
        'delay_curves': None if NO_DELAY else delay_curves,
        'router_seed': seed,
        'smooth_logits': SMOOTH_SIGMA0 > 0,
    }
    vit = create_vit_model(**model_params)
    # superseded std-only version (gamed by outlier-salting, run 438bcf1c):
    # constraints = [
    #     MinStdConstraint(column=MDMM_OUTPUT_COLUMNS[p], min_value=MDMM_MIN_STD[p],
    #                      scale=MDMM_SCALE, damping=MDMM_DAMPING, name=f"std_{p}")
    #     for p in ("x", "y", "cotA", "cotB")
    # ]
    # superseded MAD-only version (gamed by outlier-salting -- zero truth
    # correlation despite satisfying the dispersion floor, see const block above):
    # constraints = [
    #     MinMadConstraint(column=MDMM_OUTPUT_COLUMNS[p], min_value=MDMM_MIN_MAD[p],
    #                      scale=MDMM_SCALE, damping=MDMM_DAMPING, name=f"mad_{p}")
    #     for p in ("x", "y", "cotA", "cotB")
    # ]
    constraints = [
        MinCorrConstraint(column=MDMM_OUTPUT_COLUMNS[p], label_column=MDMM_LABEL_COLUMNS[p],
                          min_value=MDMM_MIN_CORR[p],
                          scale=MDMM_SCALE, damping=MDMM_DAMPING, name=f"corr_{p}")
        for p in ("x", "y", "cotA", "cotB")
    ]
    model = MDMM(vit, constraints, constraint_samples=MDMM_CONSTRAINT_SAMPLES, name="mdmm_vit")
    logging.info(f"Model created with parameters: {model_params}")
    # old (std campaign): logging.info(f"MDMM constraints: min std {MDMM_MIN_STD} ...")
    # old (MAD campaign): logging.info(f"MDMM constraints: min MAD {MDMM_MIN_MAD} ...")
    logging.info(f"MDMM constraints: min corr {MDMM_MIN_CORR} on output columns "
                 f"{MDMM_OUTPUT_COLUMNS} vs label columns {MDMM_LABEL_COLUMNS} "
                 f"(scale={MDMM_SCALE}, damping={MDMM_DAMPING})")
    model.summary(print_fn=logging.info)

    logging.info("Compiling model...")
    model.compile(
        optimizer=tf.keras.optimizers.Nadam(learning_rate=1e-3),
        loss=custom_loss,
    )
    logging.info("Model compiled with Nadam optimizer and custom_loss.")

    logging.info("Creating data generators from TFRecords...")
    validation_generator = OptimizedDataGenerator(
        load_from_tfrecords_dir= tfrecords_dir_val,
        shuffle=True,
        seed=seed,
        quantize=False,
    )
    logging.info("Validation generator created.")
    training_generator = OptimizedDataGenerator(
        load_from_tfrecords_dir = tfrecords_dir_train,
        shuffle=True,
        seed=seed,
        quantize=False,
    )
    logging.info("Training generator created.")

    base_dir = f'{trained_models_dir}/{N_SLICES}slice_softrouter_mdmm_{EPOCHS}ep_ThOf{threshold_offset}_ThL{thr_low}_ThH{thr_high}/ViT_model-{fingerprint}-checkpoints'
    logging.info(f"Base output directory: {base_dir}")
    checkpoints_dir = os.path.join(base_dir, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    checkpoint_filepath = os.path.join(checkpoints_dir, 'weights.{epoch:02d}-t{loss:.2f}-v{val_loss:.2f}.weights.h5')
    logging.info(f"Checkpoints will be saved to: {checkpoint_filepath}")

    logging.info("Setting up Callbacks...")
    mcp = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            save_weights_only=True,
            save_freq='epoch'
    )
    csv_log_path = f'{base_dir}/training_log.csv'
    csv_logger = tf.keras.callbacks.CSVLogger(csv_log_path, append=True)
    logging.info(f"Training history will be logged to: {csv_log_path}")
    scheduler_callback = HoldAnnealingScheduler(
        schedule='cosine',
        target_layer_name='soft_quantizer_output',
        initial_k=1.0,
        final_k=67.0,
        verbose=1,
        anneal_epochs=ANNEAL_EPOCHS,
    )
    logging.info(f"Quantizer k: 1 -> 67 over {ANNEAL_EPOCHS} epochs, then held "
                 f"(fit budget is {EPOCHS})")
    quantizer_log_path = f"{base_dir}/soft_quantizer_state_log.csv"
    quantizer_logger = SoftQuantizeLoggerCallback(
        log_filepath=quantizer_log_path,
        layer_name="soft_quantizer_output"
    )
    logging.info(f"SoftQuantizeLayer state will be logged to: {quantizer_log_path}")
    abort_bad = AbortOnStuck(threshold=STUCK_THRESHOLD, patience=STUCK_PATIENCE)

    mdmm_log_path = f"{base_dir}/mdmm_state_log.csv"
    sample_inputs, sample_labels = validation_generator[0]
    sample_labels = np.asarray(sample_labels)
    mdmm_logger = MDMMStateLoggerCallback(
        log_filepath=mdmm_log_path,
        constraints=constraints,
        sample_inputs=sample_inputs,
        sample_labels=sample_labels,
        inner_model=vit,
    )
    logging.info(f"MDMM lambdas/spreads will be logged to: {mdmm_log_path}")

    delay_refresh = DelayRefreshCallback(
        delay_curves,
        quantizer=vit.get_layer("soft_quantizer_output"),
        router=vit.get_layer("soft_router"),
        log_path=os.path.join(base_dir, "delay_status_log.csv"),
        verbose=1,
        # Rebuild the LUT before every training step. The thresholds move once
        # per batch, so a once-an-epoch LUT was up to 31 updates stale by the
        # end of an epoch and the validation pass saw the stalest version of
        # all. Costs ~1.25 s on a ~28 s epoch (39 ms x 32 steps).
        per_batch=True,
    )
    if NO_DELAY:
        delay_refresh = SliceThresholdLogger(
            quantizer=vit.get_layer("soft_quantizer_output"),
            router=vit.get_layer("soft_router"),
            log_path=os.path.join(base_dir, "delay_status_log.csv"),
            verbose=1,
        )
    all_callbacks = [delay_refresh, mcp, csv_logger, scheduler_callback,
                     quantizer_logger, mdmm_logger, abort_bad]
    if SMOOTH_SIGMA0 > 0:
        all_callbacks.append(SmoothSigmaScheduler(
            vit.get_layer("soft_router"), SMOOTH_SIGMA0, SMOOTH_EPOCHS))
        logging.info(f"Router smoothing ON: sigma {SMOOTH_SIGMA0} -> 0 on a cosine "
                     f"over {SMOOTH_EPOCHS} epochs, then held at 0")
    else:
        logging.info("Router smoothing OFF (SOFTROUTER_SMOOTH_SIGMA0=0)")

    # Optimizer + multiplier state, written every epoch (~a few MB) so a crashed
    # run resumes warm instead of re-deriving Nadam's moments and restarting the
    # MDMM multipliers from zero.
    all_callbacks.append(EpochTimer(os.path.join(base_dir, 'epoch_times.csv')))

    opt_state_path = os.path.join(base_dir, 'opt_state')
    opt_ckpt = tf.train.Checkpoint(optimizer=model.optimizer,
                                   constraints=list(constraints))
    all_callbacks.append(OptimizerStateCheckpoint(opt_ckpt, opt_state_path))

    # --- Mid-run resume: base_dir/fingerprint/thresholds are all deterministic functions of
    # `seed` alone, so a relaunch with the same seed recomputes the same checkpoints_dir. If a
    # prior (interrupted) attempt already logged epochs here, pick up from the last one instead
    # of retraining from epoch 0.
    initial_epoch = 0
    if os.path.exists(csv_log_path):
        with open(csv_log_path) as f:
            prior_rows = list(csv.DictReader(f))
        if prior_rows:
            ckpt_files = glob.glob(os.path.join(checkpoints_dir, "weights.*.weights.h5"))
            if ckpt_files:
                latest_ckpt = max(
                    ckpt_files,
                    key=lambda p: int(re.search(r"weights\.(\d+)-", os.path.basename(p)).group(1))
                )
                initial_epoch = int(prior_rows[-1]["epoch"]) + 1
                logging.info(f"Resuming run from epoch {initial_epoch}, loading weights from {latest_ckpt}")
                model.load_weights(latest_ckpt)
                # Deferred restore: slot variables do not exist yet, so the saved
                # values land when the optimizer creates them on the first step.
                if glob.glob(opt_state_path + '*'):
                    try:
                        opt_ckpt.read(opt_state_path).expect_partial()
                        logging.info("Optimizer state restored (warm Nadam moments, "
                                     "MDMM multipliers preserved)")
                    except Exception as e:
                        logging.warning(f"Optimizer state restore failed ({e}); "
                                        "continuing with a cold optimizer")
                else:
                    logging.info("No optimizer state found; cold optimizer "
                                 "(expected for runs started before this was added)")
            else:
                logging.warning(f"{csv_log_path} has prior rows but no checkpoint files found in "
                                 f"{checkpoints_dir}; starting fresh from epoch 0")

    logging.info("--- Starting model.fit() ---")
    history = model.fit(
            x=training_generator,
            validation_data=validation_generator,
            callbacks=all_callbacks,
            epochs=EPOCHS,
            initial_epoch=initial_epoch,
            shuffle=False,
            verbose=1
        )
    logging.info("--- Model training finished for this run ---")

    with open(csv_log_path) as f:
        full_log_rows = list(csv.DictReader(f))
    val_losses = [float(r["val_loss"]) for r in full_log_rows] if full_log_rows else [np.inf]
    best_val_loss = float(min(val_losses))
    epochs_run = len(val_losses)
    # A NaN val_loss fails EVERY comparison, so `nan >= ESCAPE_BELOW` is False and
    # a diverged run would be journalled as healthy and counted toward TARGET_RUNS
    # (and pulled into the median). Test finiteness explicitly.
    stuck = (not np.isfinite(best_val_loss)) or best_val_loss >= ESCAPE_BELOW
    # Attempt 1 diverged: best val_loss 1082 at epoch 28, then ~85,000 for the
    # remaining 7,000 epochs. Both tests above passed it as healthy. A best that
    # lands in the first 1% of the budget while the tail sits far above it is a
    # diverged run, not a converged one.
    if not stuck and epochs_run > 200:
        best_epoch = int(np.argmin(val_losses))
        tail = float(np.median(val_losses[-100:]))
        if best_epoch < 0.01 * EPOCHS and tail > best_val_loss + abs(best_val_loss):
            stuck = True
            logging.warning(f"Marked stuck: diverged (best {best_val_loss:.1f} at epoch "
                            f"{best_epoch}, tail median {tail:.1f})")

    final_thresholds, final_levels = None, None
    try:
        with open(quantizer_log_path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = rows[-1]
            final_thresholds = [float(last[f"threshold_{i}"]) for i in range(num_thresholds)]
            final_levels = [float(last[f"level_{i}"]) for i in range(len(random_thresholds) + 1)]
    except Exception as e:
        logging.warning(f"Could not read final thresholds/levels from {quantizer_log_path}: {e}")

    rec = {
        "status": "completed",
        "run_index": run_index,
        "seed": seed,
        "fingerprint": fingerprint,
        "timestamp": timestamp,
        "threshold_offset": threshold_offset,
        "init_thresholds": random_thresholds,
        "thr_low": thr_low,
        "thr_high": thr_high,
        "final_thresholds": final_thresholds,
        "final_slices": vit.get_layer("soft_router").selected_indices(),
        # The no-delay arm still builds a DelayCurves object (the thresholds are
        # sampled through it) but no layer consumes it, so reporting its status
        # here would describe a LUT that never touched the data.
        "delay_status": None if NO_DELAY else delay_curves.last_status,
        "no_delay": NO_DELAY,
        "final_levels": final_levels,
        "best_val_loss": best_val_loss,
        "epochs_run": epochs_run,
        "stuck": stuck,
        "time_stamps": TIME_STAMPS,
        "checkpoint_dir": base_dir,
    }
    append_event(rec)
    logging.info(f"Run record appended to: {threshold_runs_path} -> {rec}")

    if stuck:
        logging.info(f"[run seed={seed}] STUCK (epochs={epochs_run}, best_val={best_val_loss:.1f})")
    else:
        med, n = running_median()
        logging.info(f"[run seed={seed}] escaped (best_val={best_val_loss:.1f}); running median over {n} runs = {med}")

    return stuck

if __name__ == "__main__":
    import argparse

    # Subprocess-only entry point: one seed per process (GPU memory fully released
    # on exit). Campaign orchestration -- random seed draws, retries, resume,
    # median -- lives in run_orchestrator_2ns5ns_mdmm.py.
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--run_index', type=int, required=True)
    args = parser.parse_args()
    # Uncaught exceptions (OOM, etc.) crash the subprocess with exit code 1 --
    # the orchestrator detects this via returncode and retries.
    main(seed=args.seed, run_index=args.run_index)
    sys.exit(0)
