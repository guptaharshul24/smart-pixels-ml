#!/usr/bin/env bash
# Chain the 71-slice campaign -> 101-slice TFRecords -> 101-slice campaign,
# and keep each phase alive without being asked.
#
# Why a supervisor and not a one-shot chain. A `wait-then-launch` script dies
# with the session pod, and this pod has been culled roughly every 24 h, which
# is what has repeatedly stalled this work. This script is written so that
# running it AGAIN after a cull is always the right and only recovery action:
# every phase is checked against state on disk, not against anything this
# process remembers, so a restart resumes rather than redoes. Re-running it
# while it is already running is a no-op (flock).
#
# Phases, evaluated every POLL seconds:
#   A  71-slice campaign    -> orchestrator with SOFTROUTER_NO_DELAY=1
#   B  101-slice TFRecords  -> generate_tfr_101slice_noise_corr_contained.py
#   C  101-slice campaign   -> orchestrator with SOFTROUTER_N_SLICES=101
#
# A and B run CONCURRENTLY on purpose: B is CPU and disk only, A holds the GPU,
# so generating while the last 71-slice run finishes costs nothing and saves
# hours. C waits for both.
#
# Usage:
#   nohup ./supervise_campaigns.sh > /dev/null 2>&1 &
#   tail -f supervisor.log
#
# Stop it with:  rm -f STOP_SUPERVISOR  is NOT it -- create that file instead:
#   touch STOP_SUPERVISOR     (it exits at the next poll; children keep running)

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADC="$(cd "$HERE/../.." && pwd)"
PY=/work/users/harshul-cern/smartpixels/pixi-env/.pixi/envs/default/bin/python
BASE=/work/projects/SmartPixML/dataset_3srb_16x16_50x12P5_centeredIncidence_10ps_300k_convolved_to_200ps/shuffled_3d
LOG="$HERE/supervisor.log"
POLL=300
TARGET_RUNS=5          # must match run_orchestrator_softrouter.py
CONCURRENCY=3          # must match run_orchestrator_softrouter.py

CAMP71="$BASE/trained_models_router71_delay_mdmm_vitd_nodelay"
CAMP101="$BASE/trained_models_router71_delay_mdmm_vitd_nodelay_101sl"
TFR101="$BASE/TFR_files_101slice_noise_corr_contained"

log(){ echo "$(date -Is) $*" >> "$LOG"; }

# One supervisor at a time. Without this, two invocations would each launch an
# orchestrator and the campaign would run at 6 concurrent trainers on a GPU
# that was benchmarked at 3.
exec 9>"$HERE/.supervisor.lock" || exit 1
flock -n 9 || { log "another supervisor holds the lock; exiting"; exit 0; }

# Non-stuck completed runs in a campaign journal. Missing journal -> 0.
done_runs(){
  local j="$1/router71_delay_runs.jsonl"
  [ -f "$j" ] || { echo 0; return; }
  "$PY" -I -c "
import json,sys
n=0
for line in open('$j'):
    if line.strip():
        r=json.loads(line)
        if r.get('status')=='completed' and not r.get('stuck'): n+=1
print(n)" 2>/dev/null || echo 0
}

orch_running(){ pgrep -f 'run_orchestrator_softrouter\.py' >/dev/null 2>&1; }
# Trainers left over from a previous orchestrator (they reparent to PID 1 and
# survive it). The orchestrator now refuses to resume a seed that is already
# being trained, but there is no point starting one at all while every
# concurrency slot is held: it would scan, find nothing to do and exit, and the
# next poll would start it again.
# Matches ANY train_loop_*.py: trainers launched before a script rename keep
# the old filename in their argv, and a pattern pinned to the new name would
# miss them and let an orchestrator start beside a full GPU.
# pgrep -c PRINTS 0 and EXITS 1 when nothing matches, so a trailing `|| echo 0`
# emits two lines and every numeric test on it fails, which silently blocked
# the launch in exactly the case this guard exists for (no trainers alive
# after a pod cull). Capture first, default after.
n_trainers(){ local n; n=$(pgrep -fc 'train_loop_[a-z0-9_]*\.py' 2>/dev/null); [ -n "$n" ] || n=0; echo "$n"; }
slots_free(){ [ "$(n_trainers)" -lt "$CONCURRENCY" ]; }
gen_running(){  pgrep -f 'generate_tfr_101slice_noise_corr_contained\.py' >/dev/null 2>&1; }
tfr_ready(){ [ -d "$TFR101/TFR_train" ] && [ -d "$TFR101/TFR_val" ] \
             && [ -n "$(ls "$TFR101/TFR_train"/*.tfrecord 2>/dev/null)" ] \
             && [ -n "$(ls "$TFR101/TFR_val"/*.tfrecord 2>/dev/null)" ]; }

# The orchestrator hard-codes its log filename, so both campaigns would append
# to one file. Roll it aside with a phase tag before each launch.
roll_log(){
  [ -f "$HERE/run_orchestrator_softrouter.out" ] && \
    mv "$HERE/run_orchestrator_softrouter.out" \
       "$HERE/run_orchestrator_softrouter_$1_$(date +%Y%m%d-%H%M%S).out"
}

log "=== supervisor started (poll ${POLL}s, target ${TARGET_RUNS} runs/campaign) ==="

while true; do
  [ -f "$HERE/STOP_SUPERVISOR" ] && { log "STOP_SUPERVISOR present; exiting (children untouched)"; exit 0; }

  d71=$(done_runs "$CAMP71")
  d101=$(done_runs "$CAMP101")

  # --- phase B: TFRecords. Independent of A, so start it as early as possible.
  if ! tfr_ready; then
    if gen_running; then
      :
    else
      log "phase B: 101-slice TFRecords missing -> launching generator"
      ( cd "$ADC" && nohup "$PY" -I generate_tfr_101slice_noise_corr_contained.py \
          > "$ADC/generate_tfr_101slice_noise_corr_contained.out" 2>&1 & )
      sleep 20
    fi
  fi

  # --- phase A: finish the 71-slice campaign
  if [ "$d71" -lt "$TARGET_RUNS" ]; then
    if ! orch_running && ! slots_free; then
      log "phase A: $(n_trainers) trainer(s) already hold every slot; not starting an orchestrator"
    elif ! orch_running; then
      log "phase A: 71-slice at $d71/$TARGET_RUNS and no orchestrator -> (re)launching"
      roll_log 71sl
      ( cd "$HERE" && SOFTROUTER_NO_DELAY=1 nohup "$PY" -u run_orchestrator_softrouter.py \
          > /dev/null 2>&1 & )
      sleep 20
    fi
    sleep "$POLL"; continue
  fi

  # --- phase C: the 101-slice campaign, once A is done and B is ready
  if [ "$d101" -lt "$TARGET_RUNS" ]; then
    if ! tfr_ready; then
      log "phase C: waiting on TFRecords (71-slice campaign is complete at $d71)"
      sleep "$POLL"; continue
    fi
    if ! orch_running && ! slots_free; then
      log "phase C: $(n_trainers) trainer(s) already hold every slot; not starting an orchestrator"
    elif ! orch_running; then
      log "phase C: 101-slice at $d101/$TARGET_RUNS and no orchestrator -> (re)launching"
      roll_log 101sl
      ( cd "$HERE" && SOFTROUTER_N_SLICES=101 SOFTROUTER_NO_DELAY=1 \
          nohup "$PY" -u run_orchestrator_softrouter.py > /dev/null 2>&1 & )
      sleep 20
    fi
    sleep "$POLL"; continue
  fi

  log "both campaigns complete (71-slice $d71, 101-slice $d101); supervisor exiting"
  exit 0
done
