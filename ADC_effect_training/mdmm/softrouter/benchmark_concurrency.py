"""How many ViT_d trainers should share the one A100-40GB?

Runs the REAL training script at each concurrency level -- same model, dataset,
batch size, loss, MDMM constraints and callbacks, only a handful of epochs and
pointed at a scratch directory so the campaign journal is never touched. A
reimplementation would measure a different thing, and the delay layer's gathers
over (B,16,16,71) are exactly the part a simplified benchmark would omit.

WHAT IS MEASURED, and why it is not the obvious thing:

  Per-run seconds/epoch always gets WORSE with more trainers. That is expected
  and is NOT the answer. The question is aggregate throughput: N trainers at
  1.6x the per-run epoch time still finish the campaign faster than one at a
  time. The decision metric is epochs/hour summed over the running trainers.

  WARMUP_EPOCHS are discarded. The first epochs carry CUDA init, the data
  generator build, XLA/graph tracing and the first checkpoint write, which is
  one-off cost that would flatter low concurrency (it is amortized over fewer
  measured epochs at high concurrency).

  Peak GPU memory comes from tf.config.experimental.get_memory_info inside each
  trainer, written by EpochTimer, because nvidia-smi reports [Insufficient
  Permissions] for memory on this pod.

The ladder stops early: if a level fails to start (OOM) or its aggregate
throughput falls below the previous level's, there is no reason to try more.
"""
import argparse
import csv
import glob
import json
import os
import secrets
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = "/work/users/harshul-cern/smartpixels/pixi-env/.pixi/envs/default/bin/python"
TRAINER = os.path.join(HERE, "train_loop_softrouter_mdmm.py")
SCRATCH = "/work/users/harshul-cern/smartpixels/bench_router71_vitd"

WARMUP_EPOCHS = 3        # discarded: CUDA init, generator build, graph tracing
MEASURE_EPOCHS = 8       # kept
TOTAL_EPOCHS = WARMUP_EPOCHS + MEASURE_EPOCHS
STAGGER_S = 45           # between starts, so N processes do not init CUDA at once
POLL_S = 20


def epoch_time_files(root):
    return glob.glob(os.path.join(root, "**", "epoch_times.csv"), recursive=True)


def read_times(path):
    try:
        with open(path) as f:
            return [r for r in csv.DictReader(f) if r.get("epoch") not in (None, "", "epoch")]
    except Exception:
        return []


def run_level(n, keep_going=True):
    """Launch n trainers, wait for all to finish, return their measured stats."""
    level_dir = os.path.join(SCRATCH, f"n{n}")
    if os.path.exists(level_dir):
        shutil.rmtree(level_dir)
    os.makedirs(level_dir, exist_ok=True)

    env = os.environ.copy()
    env["SOFTROUTER_EPOCHS"] = str(TOTAL_EPOCHS)
    env["SOFTROUTER_MODELS_DIR"] = level_dir

    procs, seeds = [], []
    for i in range(n):
        seed = secrets.randbits(31)
        seeds.append(seed)
        log = open(os.path.join(level_dir, f"trainer_{i}_seed{seed}.log"), "w")
        p = subprocess.Popen(
            [PYTHON, "-u", TRAINER, "--seed", str(seed), "--run_index", str(i)],
            cwd=level_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        procs.append((p, log, seed))
        print(f"  [n={n}] started trainer {i} seed {seed} pid {p.pid}", flush=True)
        if i < n - 1:
            time.sleep(STAGGER_S)

    t_start = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(POLL_S)
    wall = time.time() - t_start
    for _, log, _ in procs:
        log.close()

    rcs = [p.returncode for p, _, _ in procs]
    rows = []
    for path in epoch_time_files(level_dir):
        recs = read_times(path)
        kept = [r for r in recs if int(r["epoch"]) >= WARMUP_EPOCHS]
        if not kept:
            continue
        secs = [float(r["seconds"]) for r in kept]
        peaks = [float(r["gpu_peak_mb"]) for r in kept if r["gpu_peak_mb"] != "nan"]
        rows.append({
            "s_per_epoch": sum(secs) / len(secs),
            "epochs_measured": len(secs),
            "peak_mb": max(peaks) if peaks else float("nan"),
        })

    if not rows:
        return {"n": n, "ok": False, "returncodes": rcs,
                "note": "no epoch_times.csv rows past warm-up -- see trainer logs"}

    mean_s = sum(r["s_per_epoch"] for r in rows) / len(rows)
    return {
        "n": n,
        "ok": all(rc == 0 for rc in rcs) and len(rows) == n,
        "returncodes": rcs,
        "trainers_reporting": len(rows),
        "s_per_epoch_mean": mean_s,
        "s_per_epoch_each": [round(r["s_per_epoch"], 2) for r in rows],
        "aggregate_epochs_per_hour": 3600.0 / mean_s * len(rows),
        "peak_mb_per_proc": round(max(r["peak_mb"] for r in rows), 1),
        "peak_mb_total_est": round(sum(r["peak_mb"] for r in rows), 1),
        "wall_s": round(wall, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,2,3,4,5",
                    help="concurrency levels to try, in order")
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",")]

    os.makedirs(SCRATCH, exist_ok=True)
    results, best = [], None
    for n in levels:
        print(f"\n=== concurrency {n} ===", flush=True)
        r = run_level(n)
        results.append(r)
        print("  " + json.dumps(r), flush=True)
        with open(os.path.join(SCRATCH, "benchmark_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        if not r.get("ok"):
            print(f"  level {n} did not complete cleanly -- stopping the ladder", flush=True)
            break
        if best and r["aggregate_epochs_per_hour"] <= best["aggregate_epochs_per_hour"]:
            print(f"  aggregate throughput did not improve over n={best['n']} "
                  f"-- stopping the ladder", flush=True)
            break
        best = r

    print("\n=== summary ===")
    print(f"{'n':>2}  {'s/epoch (mean)':>15}  {'agg epochs/hr':>14}  "
          f"{'peak MB/proc':>13}  {'speedup':>8}")
    base = next((x["aggregate_epochs_per_hour"] for x in results
                 if x.get("ok") and x["n"] == 1), None)
    for r in results:
        if not r.get("ok"):
            print(f"{r['n']:>2}  FAILED: {r.get('note', r.get('returncodes'))}")
            continue
        sp = (r["aggregate_epochs_per_hour"] / base) if base else float("nan")
        print(f"{r['n']:>2}  {r['s_per_epoch_mean']:>15.1f}  "
              f"{r['aggregate_epochs_per_hour']:>14.1f}  "
              f"{r['peak_mb_per_proc']:>13.0f}  {sp:>7.2f}x")

    if best:
        hrs = 10000 / (best["aggregate_epochs_per_hour"] / best["n"]) / 24
        print(f"\nfastest stable: n={best['n']}  "
              f"({best['aggregate_epochs_per_hour']:.0f} epochs/hr aggregate)")
        print(f"a 10,000-epoch run at that level takes ~{hrs:.1f} days; "
              f"{best['n']} of them finish together")
    print(f"\nresults: {os.path.join(SCRATCH, 'benchmark_results.json')}")


if __name__ == "__main__":
    main()
