import os
import csv
import glob
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The campaign directory on /work (125 GB, 3,000 Transformer checkpoints) was
# DELETED on 2026-11-15 to reclaim space: Stage 1, 1ns/6ns time stamps [5, 30],
# non-contained clusters and no MDMM, so none of its numbers transfer to the
# current 2ns/5ns MDMM work. It converged cleanly (5 of 6 seeds within 0.8 mV on
# thr0, median [13.98, 30.61, 71.93] mV) and is kept as a result, which is why
# the per-run CSV logs, the journal and the median JSON were copied here first.
# This script therefore reads the archived logs, not /work.
trained_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "archived_logs")
threshold_runs_path = os.path.join(trained_models_dir, "threshold_runs_rnd_thr_noise_corr.jsonl")

# Known-stuck fingerprints (from the JSONL) get excluded from the plot.
stuck_fingerprints = set()
if os.path.exists(threshold_runs_path):
    for line in open(threshold_runs_path):
        if line.strip():
            r = json.loads(line)
            if r.get("stuck", False):
                stuck_fingerprints.add(r["fingerprint"])

# Discover checkpoint dirs directly (not from the JSONL) so in-progress runs show up too,
# not just completed ones. Sort by creation time (not path string) so "Run N" matches actual
# chronological run order -- the dir names embed thr_low/thr_high which sort unrelated to that.
ckpt_dirs = glob.glob(os.path.join(trained_models_dir, "2t_rnd_thr_noise_corr_5000ep_*", "Transformer_model-*-checkpoints"))
ckpt_dirs = [d for d in ckpt_dirs if os.path.basename(d).split("-")[1] not in stuck_fingerprints]
# Chronological order comes from the JOURNAL's run_index, not from ctime. The
# original code used os.path.getctime, which was correct while the directories
# sat on /work in creation order; the archived copies were all written in the
# same second, so ctime no longer carries that information. run_index is the
# recorded truth and survives copying.
_order = {}
if os.path.exists(threshold_runs_path):
    for line in open(threshold_runs_path):
        if line.strip():
            r = json.loads(line)
            if "fingerprint" in r and "run_index" in r:
                _order[r["fingerprint"]] = r["run_index"]
ckpt_dirs = sorted(ckpt_dirs,
                   key=lambda d: _order.get(os.path.basename(d).split("-")[1],
                                            10**6))

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
RUNS = [(f"Run {i+1}", os.path.basename(d).split("-")[1], d, colors[i % len(colors)])
        for i, d in enumerate(ckpt_dirs)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for label, fp, ckpt_dir, color in RUNS:
    path = os.path.join(ckpt_dir, "training_log.csv")
    epochs, losses, val_losses = [], [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            losses.append(float(row["loss"]))
            val_losses.append(float(row["val_loss"]))
    legend_label = f"{label} ({fp}, {len(epochs)} epochs)"
    axes[0].plot(epochs, losses, label=legend_label, color=color)
    axes[1].plot(epochs, val_losses, label=legend_label, color=color)

axes[0].set_title("Training loss")
axes[1].set_title("Validation loss")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

fig.suptitle("Correlated noise, 5000ep target (1ns/6ns)")
plt.tight_layout()
out = "/home/harshul-cern/harshul/smart-pixels-ml/ADC_effect_training/plotting/rnd_thr_noise_corr_1ns6ns/run_losses_rnd_thr_noise_corr_1ns6ns.png"
plt.savefig(out, dpi=120)
print(f"saved to {out}")
