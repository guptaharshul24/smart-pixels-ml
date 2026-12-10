"""
Orchestrator for the 2ns/5ns MDMM threshold search.
No TF imports -- the subprocess gets the full GPU memory budget (no CUDA context leak).

Bookkeeping (all state lives in the JSONL, nothing in code):
- Seeds are drawn fresh from OS entropy per run (no fixed pool). Reproducible
  because the training subprocess journals a "started" event (seed, fingerprint,
  init thresholds) before training, and fingerprint/thresholds derive
  deterministically from the seed.
- Resume: "started" events without a matching "completed" event are resumed first
  (the training script's mid-run checkpoint resume picks up from the last epoch).
- Failures: every non-zero subprocess exit is journaled as a "failed" event with
  the return code and attempt number; seeds that exhaust their retries are
  journaled as "abandoned" and never retried again. The JSONL is a full audit
  trail of the campaign.
"""

import os
import sys
import json
import time
import secrets
import logging
import argparse
import threading
import subprocess
import numpy as np

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("run_orchestrator_softrouter.out"),
        logging.StreamHandler(),
    ],
)

# ── constants ─────────────────────────────────────────────────────────────────
TRAINED_MODELS_DIR = (
    "/home/harshul-cern/work/projects/SmartPixML/"
    "dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/"
    # One directory per campaign, never shared: a journal mixing two model or
    # training configurations would let the median threshold be taken across
    # them. Must match CAMPAIGN_TAG in train_loop_softrouter_mdmm.py.
    # Campaigns before 2026-12-02 used the prefix
    # trained_models_router71_delay_mdmm; those directories keep their names
    # (renaming them would break resume and the recorded checkpoint paths).
    #   (untagged)              shallow (64,) head, run 1, seed 83679653
    #   _vitd                   deep (256,128,64) head, dropout 0.1,
    #                           delay LUT refreshed once per epoch. ARCHIVED.
    #   _vitd_perbatch_do02     deep head, dropout 0.2, delay LUT refreshed
    #                           before every training step.
    #   _vitd_nodelay           deep head, dropout 0.1, NO DelayShiftLayer.
    #                           Control arm: DelayShiftLayer zeroes each pixel's
    #                           first round(d/0.2ns) slices (8 for a 16,000 e-
    #                           pixel, 39-43 near threshold), so the early
    #                           slices the router should choose between are
    #                           empty. This arm asks whether the router behaves
    #                           when they are not. Launch with
    #                           SOFTROUTER_NO_DELAY=1 on BOTH this and the trainer.
    #   ..._101sl               the 101-slice (20.2 ns) variant of either arm
    "shuffled_3d/trained_models_softrouter_mdmm"
    + ("_vitd_nodelay" if os.environ.get("SOFTROUTER_NO_DELAY", "0") == "1"
       else "_vitd_perbatch_do02")
    + ("_o21parity" if float(os.environ.get("SOFTROUTER_SMOOTH_SIGMA0", "4") or 0) > 0
       else "")
    + ("" if os.environ.get("SOFTROUTER_N_SLICES", "71") == "71"
       else "_" + os.environ["SOFTROUTER_N_SLICES"] + "sl")
)
JSONL_PATH = os.path.join(
    TRAINED_MODELS_DIR,
    "router71_delay_runs.jsonl",
)
MEDIAN_PATH = os.path.join(
    TRAINED_MODELS_DIR,
    "median_thresholds_router71_delay.json",
)
TRAINING_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "train_loop_softrouter_mdmm.py",
)
PYTHON = sys.executable

TIME_STAMPS = [10, 25]
TARGET_RUNS = 5
MAX_RETRIES_PER_SEED = 3
RETRY_WAIT_S = 30
# Trainers sharing the one A100-40GB. The campaign is input-bound rather than
# compute-bound (0.77 s/step for a 420k-parameter model, 122% CPU), so concurrent
# trainers overlap on the GPU instead of queueing behind each other. Set from the
# benchmark ladder, overridable with --concurrency.
CONCURRENCY = 3
STAGGER_S = 90


def load_events():
    events = []
    if os.path.exists(JSONL_PATH):
        for line in open(JSONL_PATH):
            if line.strip():
                events.append(json.loads(line))
    return events


def append_event(rec):
    os.makedirs(TRAINED_MODELS_DIR, exist_ok=True)
    with open(JSONL_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")


def completed_records(events=None):
    events = load_events() if events is None else events
    return [e for e in events if e.get("status", "completed") == "completed"]


def campaign_state():
    """Returns (n_completed_non_stuck, pending [(seed, run_index)...], next_run_index)."""
    events = load_events()
    completed_seeds = {e["seed"] for e in completed_records(events)}
    abandoned_seeds = {e["seed"] for e in events if e.get("status") == "abandoned"}
    n_completed = sum(1 for e in completed_records(events) if not e.get("stuck", False))

    pending, seen = [], set()
    for e in events:
        if (e.get("status") == "started"
                and e["seed"] not in completed_seeds
                and e["seed"] not in abandoned_seeds
                and e["seed"] not in seen):
            pending.append((e["seed"], e["run_index"]))
            seen.add(e["seed"])

    indices = [e["run_index"] for e in events if "run_index" in e]
    next_index = (max(indices) + 1) if indices else 0
    return n_completed, pending, next_index


def write_median():
    non_stuck = [r for r in completed_records() if not r.get("stuck", False)]
    if not non_stuck:
        return
    thresholds = np.array([r["final_thresholds"] for r in non_stuck])
    summary = {
        "n_runs": len(non_stuck),
        "median_thresholds": np.median(thresholds, axis=0).tolist(),
        "levels": [0.0, 1.0, 2.0, 3.0],
        "time_stamps": TIME_STAMPS,
        "note": "median over non-stuck runs; per-run details in router71_delay_runs.jsonl",
    }
    with open(MEDIAN_PATH, "w") as f:
        json.dump(summary, f, indent=1)
    logging.info(f"Median written: {summary['n_runs']} runs, thresholds={summary['median_thresholds']}")


def run_one(seed, run_index):
    """Launch the training subprocess for one seed with retries. Returns True if completed."""
    for attempt in range(1, MAX_RETRIES_PER_SEED + 2):
        logging.info(f"Launching subprocess seed={seed}, run_index={run_index} "
                     f"(attempt {attempt}/{MAX_RETRIES_PER_SEED + 1})")
        result = subprocess.run(
            [PYTHON, TRAINING_SCRIPT, "--seed", str(seed), "--run_index", str(run_index)],
            env=os.environ.copy(),
        )
        if result.returncode == 0:
            rec = next((r for r in completed_records() if r["seed"] == seed), None)
            if rec is None:
                logging.error(f"Subprocess exited 0 but no completed record for seed={seed}.")
                return False
            logging.info(f"--- Run done (run_index={run_index}, seed={seed}, "
                         f"stuck={rec.get('stuck', False)}, best_val={rec.get('best_val_loss')}) ---")
            return True

        append_event({
            "status": "failed",
            "seed": seed,
            "run_index": run_index,
            "attempt": attempt,
            "returncode": result.returncode,
            "timestamp": time.strftime("%Y%m%d-%H%M%S"),
        })
        if attempt > MAX_RETRIES_PER_SEED:
            logging.error(f"Subprocess failed {attempt} times for seed={seed}; giving up on it.")
            return False
        logging.warning(f"Subprocess failed (exit code {result.returncode}) for seed={seed}; "
                        f"waiting {RETRY_WAIT_S}s before retry.")
        time.sleep(RETRY_WAIT_S)


_claim_lock = threading.Lock()
_inflight = set()          # run_indices currently held by a worker


def live_trainer_seeds():
    """Seeds currently being trained by a process this orchestrator does NOT own.

    The journal is this orchestrator's only memory, and it cannot distinguish
    "still running" from "was interrupted": both look like a `started` record
    with no `completed` one. That is correct after a crash and WRONG when the
    previous orchestrator was killed while its trainers kept going -- the
    trainers reparent to PID 1 and survive, and resuming them starts a SECOND
    process writing the same checkpoint directory, training_log.csv and
    opt_state. That happened on 2026-11-30 (run_index 1, seed 63192869, caught
    after 41 s).

    So read the real process table, not the journal. Scanning /proc rather than
    shelling out to pgrep keeps this dependency-free and exact: it matches the
    trainer script name and parses the --seed argument from the same cmdline.
    """
    seeds = set()
    me = os.getpid()
    # Match ANY train_loop_*.py, not just the current TRAINING_SCRIPT basename.
    # A process keeps the argv it was launched with, so trainers started before
    # a script rename still show the OLD filename -- and a matcher pinned to the
    # new one would stop seeing them, which is exactly the blindness this
    # function exists to prevent. (Renamed train_loop_router71_delay_mdmm.py ->
    # train_loop_softrouter_mdmm.py on 2026-12-01 with three such runs live.)
    def _is_trainer(arg):
        base = os.path.basename(arg)
        return base.startswith('train_loop_') and base.endswith('.py')
    for entry in os.listdir('/proc'):
        if not entry.isdigit() or int(entry) == me:
            continue
        try:
            with open(f'/proc/{entry}/cmdline', 'rb') as f:
                argv = f.read().split(b'\0')
        except (OSError, IOError):
            continue                      # process exited between listdir and open
        argv = [a.decode('utf-8', 'replace') for a in argv if a]
        if not any(_is_trainer(a) for a in argv):
            continue
        if '--seed' in argv:
            try:
                seeds.add(int(argv[argv.index('--seed') + 1]))
            except (ValueError, IndexError):
                pass
    return seeds


def claim_next():
    """Reserve one (seed, run_index) for this worker, or None if the campaign is done.

    Serialized: campaign_state() derives the next run_index from the journal, and
    a run_index is only journaled once its trainer starts, so two workers reading
    concurrently would both see the same next index and collide on it. `_inflight`
    covers the window between claiming an index here and the trainer journaling
    its "started" record.
    """
    with _claim_lock:
        n_completed, pending, next_index = campaign_state()
        if n_completed + len(_inflight) >= TARGET_RUNS:
            return None
        pending = [(s, i) for (s, i) in pending if i not in _inflight]
        # Never resume a seed that already has a trainer alive (see
        # live_trainer_seeds). Such a run needs nothing from us: it is making
        # progress and will journal its own "completed" record.
        alive = live_trainer_seeds()
        skipped = [(s, i) for (s, i) in pending if s in alive]
        if skipped:
            logging.info(f"Not resuming {len(skipped)} run(s) already being trained "
                         f"by a live process: {[(s, i) for s, i in skipped]}")
        pending = [(s, i) for (s, i) in pending if s not in alive]
        if pending:
            seed, run_index = pending[0]
            logging.info(f"Resuming interrupted run: seed={seed}, run_index={run_index}")
        else:
            used_seeds = {e["seed"] for e in load_events() if "seed" in e}
            seed = secrets.randbits(31)
            while seed in used_seeds:  # ~1e-8 odds, but a collision would confuse the journal
                seed = secrets.randbits(31)
            run_index = next_index
            while run_index in _inflight:
                run_index += 1
            logging.info(f"Drew new random seed {seed} for run_index={run_index}")
        _inflight.add(run_index)
        return seed, run_index


def worker(worker_id):
    while True:
        claim = claim_next()
        if claim is None:
            logging.info(f"[worker {worker_id}] nothing left to claim; exiting")
            return
        seed, run_index = claim
        try:
            if not run_one(seed, run_index):
                # journal so campaign_state never returns this seed as pending again
                # (otherwise a persistently failing seed would loop forever)
                append_event({
                    "status": "abandoned",
                    "seed": seed,
                    "run_index": run_index,
                    "timestamp": time.strftime("%Y%m%d-%H%M%S"),
                })
                logging.error(f"Seed {seed} abandoned after repeated failures.")
        finally:
            with _claim_lock:
                _inflight.discard(run_index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--concurrency', type=int, default=CONCURRENCY,
                        help="trainers to run at once on the one GPU")
    args = parser.parse_args()

    logging.info(f"=== MDMM orchestrator started (concurrency={args.concurrency}, "
                 f"random seeds, journal-driven resume) ===")

    n_completed, pending, _ = campaign_state()
    if n_completed or pending:
        logging.info(f"Resuming campaign: {n_completed} completed (non-stuck) run(s), "
                     f"{len(pending)} interrupted run(s) to resume: {pending}")

    # Orphaned trainers from a previous orchestrator occupy GPU slots this
    # process cannot see. Counting them keeps the TOTAL at --concurrency, which
    # the benchmark fixed at 3; without this, starting an orchestrator beside 3
    # live trainers would put 6 on a GPU that OOMs at 4.
    n_alive = len(live_trainer_seeds())
    n_workers = max(0, args.concurrency - n_alive)
    if n_alive:
        logging.info(f"{n_alive} trainer(s) already running outside this orchestrator; "
                     f"starting {n_workers} worker(s) instead of {args.concurrency}")
    if n_workers == 0:
        logging.info("every concurrency slot is held by a live trainer; nothing to do")
        return

    threads = [threading.Thread(target=worker, args=(i,), daemon=False)
               for i in range(n_workers)]
    # Staggered: four trainers initializing CUDA in the same instant contend for
    # the context, and all four build their data generators at once, which is the
    # memory high-water mark of the whole run.
    for i, t in enumerate(threads):
        t.start()
        if i < len(threads) - 1:
            time.sleep(STAGGER_S)
    for t in threads:
        t.join()

    write_median()
    logging.info("=== Orchestrator finished ===")


if __name__ == "__main__":
    main()
