#!/usr/bin/env bash
# Biel observed-territory multiscale field, repair generation r2: SUBSTANTIVE local run. NOT EXECUTED: left for review.
#   bash scripts/biel_field_ms_r3/_run_multiscale_r3.sh A     lane A (4090): inputs, ladder, then its protocols of the recipe plan
#   bash scripts/biel_field_ms_r3/_run_multiscale_r3.sh B     lane B (5090): its protocols, export, examples
# Release semantics (review F6):
#  * ONE plan (`biel_field_ms_r3.py plan --lane X`, from the recipe) is executed here and checked by `verify`; lines are required or optional
#  * every attempt is recorded in logs/outcomes_<lane>.jsonl; a failed REQUIRED stage skips the rest of its protocol group (a failed setup
#    stage skips the lane); optional stages (ablation / diagnostics) are attempted and reported, never counted as required
#  * the lane is DONE only if no required stage failed in this invocation, the deadline was not reached AND `verify` passes on the artefacts
#    themselves (complete status, recorded sha256, unbounded panels for every required fit); otherwise lane_<X>.failed (exit 1, or 3 = deadline)
#  * stale markers are moved to logs/stale/ at start; nothing downstream reads markers (the final step re-verifies both lanes)
#  * the deadline is the generation budget (budget.json, written once at the first lane start, read by every invocation, retry and lane);
#    fits stop at a checkpoint and evaluations before a new part when it passes (exit 3, resumable); extending it is an explicit edit
#  * retries resume from checkpoints / completed parts (ATTEMPTS per stage); a card is owned by the shared UUID flock + a live busy check
#  * the final step (compare + receipt + report tables) runs once, under a lock, when every lane in LANES verifies
# Refuses to start while a campaign-2 unit is active. Each lane enters the memory gate. Overridable for the failure-injection tests only:
# PY, CLI, OUT, REC, LANES, RECEIPT_CMD, ATTEMPTS, RETRY_SLEEP, MS_TEST=1 (no gate, no campaign check), DEVICE=cpu (no card).
# DEVICE_EVAL (default cpu): device of the evaluation, input, ladder, export, examples and compare stages (no card is taken for them).
set -u
LANE=${1:?lane: A | B}; R=/home/jubooz/landscape_signatures
PY=${PY:-/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python}; CLI=${CLI:-$R/scripts/biel_field_ms_r3/biel_field_ms_r3.py}
OUT=${OUT:-$R/v2_data/biel_field_multiscale_20261019_r3}; REC=${REC:-$R/config/biel_field_ms_recipe_20261019_r3.json}; LANES=${LANES:-A B}
RECEIPT_CMD=${RECEIPT_CMD:-"$PY $R/scripts/biel_field_ms_r3/write_receipt_ms_r3.py --out $OUT --recipe $REC --production"}
DEADLINE_H=${DEADLINE_H:-72}; ATTEMPTS=${ATTEMPTS:-3}; RETRY_SLEEP=${RETRY_SLEEP:-90}; DEVICE=${DEVICE:-cuda}; DEVICE_EVAL=${DEVICE_EVAL:-cpu}; MS_TEST=${MS_TEST:-0}; STALL_S=${STALL_S:-1800}
U4090=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310; U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef
case $LANE in A) CARD=${CARD:-$U4090};; B) CARD=${CARD:-$U5090};; *) echo "lane A | B" >&2; exit 2;; esac
mkdir -p $OUT/logs/stale; LOG=$OUT/logs/lane_$LANE.log; OUTC=$OUT/logs/outcomes_$LANE.jsonl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
if [ "$DEVICE" = cuda ]; then export CUDA_VISIBLE_DEVICES=$CARD; else export CUDA_VISIBLE_DEVICES=; fi
say(){ echo "[ms_r3/$LANE $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
outcome(){ printf '{"time": "%s", "lane": "%s", "kind": "%s", "group": "%s", "stage": "%s", "result": "%s", "rc": %s, "attempt": %s, "args": "%s"}\n' "$(date -Iseconds)" "$LANE" "$1" "$2" "$3" "$4" "$5" "$6" "$7" >> $OUTC; }
deadline(){ $PY $CLI budget --out $OUT --recipe $REC --hours $DEADLINE_H < /dev/null | $PY -c 'import json,sys; print(int(json.load(sys.stdin)["deadline_unix"]))'; }
own_card(){ [ "${1:-$DEVICE}" = cuda ] || return 0; exec 8>"$R/v2_data/.biel_field_gpu_${CARD}.lock"; flock -w 14400 8 || { say "could not own card $CARD within 4 h"; return 2; }
            if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$CARD"; then say "card $CARD busy"; flock -u 8; return 2; fi; }
release_card(){ [ "${1:-$DEVICE}" = cuda ] && flock -u 8 2>/dev/null; return 0; }
# stall watchdog (campaign 2 met a silent display-GPU stall: a live process with no progress): a stage whose output stays silent for STALL_S
# seconds is stopped (TERM, then KILL) and counts as a failed attempt (rc 124); the retry resumes from its last checkpoint / completed parts.
# Fits checkpoint and log every 300 s and evaluations log every part, so 1,800 s of silence is not normal progress.
watched(){ local out=$OUT/logs/stage_$LANE.out pid t; : > $out; "$@" < /dev/null >> $out 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do sleep ${WATCH_SLEEP:-2}; t=$(( $(date +%s) - $(stat -c %Y $out) ))
    if [ $t -gt $STALL_S ] && kill -0 $pid 2>/dev/null; then say "STALL: no output for ${t}s; stopping pid $pid (the retry resumes from checkpoints)"; kill $pid; sleep 10; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; cat $out >> $LOG; return 124; fi
  done; wait $pid; local rc=$?; cat $out >> $LOG; return $rc; }
run_stage(){ local kind=$1 group=$2 st=$3; shift 3; local a rc dl dev=$DEVICE
  case $st in evaluate|compare|export|examples|inputs|ladder|plan|verify) dev=$DEVICE_EVAL;; esac   # measured: evaluation is as fast on 4 CPU threads as on a card; only atoms / fits take the card
  for a in $(seq 1 $ATTEMPTS); do
    dl=$(deadline) || { say "budget unreadable"; outcome $kind $group $st budget_error 1 $a "$*"; return 1; }
    if [ "$(date +%s)" -ge "$dl" ]; then say "deadline reached before: $st $*"; outcome $kind $group $st deadline 3 $a "$*"; return 3; fi
    if own_card $dev; then
      say "start ($kind, attempt $a, $dev): $st $*"; watched $PY -u $CLI $st "$@" --recipe $REC --out $OUT --device $dev --deadline-unix $dl; rc=$?; release_card $dev
      say "rc=$rc: $st $*"
      case $rc in 0) outcome $kind $group $st ok 0 $a "$*"; return 0;; 3) outcome $kind $group $st deadline 3 $a "$*"; return 3;; *) outcome $kind $group $st failed $rc $a "$*";; esac
    else outcome $kind $group $st card_unavailable 2 $a "$*"; fi
    sleep $RETRY_SLEEP
  done; say "FAILED $ATTEMPTS attempts ($kind): $st $*"; return 1; }
final_step(){ (
  flock -w 7200 9 || { say "final lock not obtained"; exit 1; }
  for l in $LANES; do $PY $CLI verify --lane $l --out $OUT --recipe $REC < /dev/null >> $LOG 2>&1 || { say "final step waits: lane $l does not verify yet"; exit 0; }; done
  [ -f $OUT/logs/final.done ] && { say "final step already complete"; exit 0; }
  run_stage required final compare || { say "FINAL FAILED: compare"; exit 1; }
  eval "$RECEIPT_CMD" < /dev/null >> $LOG 2>&1 || { say "FINAL FAILED: receipt (it re-verifies every lane)"; exit 1; }
  date -Iseconds > $OUT/logs/final.done; say "FINAL DONE: compare + receipt written" ) 9>$OUT/.final.lock; }
lane(){
  if [ "$MS_TEST" != 1 ]; then for u in biel-field-campaign2-4090 biel-field-campaign2-5090 biel-field-campaign2-4090r; do systemctl --user is-active --quiet $u.service && { say "refused: campaign-2 unit $u is active"; exit 2; }; done; fi
  for f in lane_$LANE.done lane_$LANE.failed verify_$LANE.json; do [ -e $OUT/logs/$f ] && mv $OUT/logs/$f $OUT/logs/stale/$f.$(date +%s); done
  dl=$(deadline) || { say "budget unreadable"; exit 1; }; say "lane $LANE start (device $DEVICE${CUDA_VISIBLE_DEVICES:+ card $CUDA_VISIBLE_DEVICES}; deadline $(date -d @$dl '+%m-%d %H:%M'))"
  if [ $LANE != A ]; then   # lane A writes the input identity (and the capture-time sidecar) first
    until [ -f $OUT/inputs/identity.json ]; do
      [ -f $OUT/logs/lane_A.failed ] && { say "lane A failed before writing the inputs"; echo "lane A setup failed" > $OUT/logs/lane_$LANE.failed; exit 1; }
      [ "$(date +%s)" -ge "$dl" ] && { say "deadline while waiting for inputs"; echo deadline > $OUT/logs/lane_$LANE.failed; exit 3; }; sleep ${WAIT_SLEEP:-60}; done
  fi
  local failed=" " hit=0 req_fail=0 n=0 kind group st rest rc
  while read -r -u 3 kind group st rest; do
    n=$((n + 1))
    if [ $hit = 1 ]; then outcome $kind $group $st skipped_deadline 3 0 "$rest"; continue; fi
    if [[ "$failed" == *" setup "* || "$failed" == *" $group "* ]]; then say "skip ($kind; group $group failed): $st $rest"; outcome $kind $group $st skipped_group_failed 1 0 "$rest"; continue; fi
    run_stage $kind $group $st $rest; rc=$?
    if [ $rc = 3 ]; then hit=1; continue; fi
    if [ $rc != 0 ]; then
      if [ $kind = required ]; then failed="$failed$group "; req_fail=1; say "REQUIRED stage failed: $st $rest (group $group skipped from here)"; else say "optional stage failed (reported): $st $rest"; fi
    fi
  done 3< <($PY $CLI plan --lane $LANE --recipe $REC < /dev/null)
  $PY $CLI verify --lane $LANE --out $OUT --recipe $REC < /dev/null >> $LOG 2>&1; vrc=$?
  if [ $n -gt 0 ] && [ $req_fail = 0 ] && [ $hit = 0 ] && [ $vrc = 0 ]; then
    sha256sum $OUT/logs/verify_$LANE.json > $OUT/logs/lane_$LANE.done; say "LANE $LANE DONE (verified; $n plan lines)"; final_step; exit $?
  fi
  why="plan lines $n; required failures $req_fail; deadline $hit; verify rc $vrc"; echo "$why" > $OUT/logs/lane_$LANE.failed; say "LANE $LANE NOT DONE: $why"
  [ $hit = 1 ] && exit 3; exit 1; }
case ${2:-outer} in
  __inner) lane ;;
  outer)   [ "$MS_TEST" = 1 ] && { lane; exit $?; }; exec bash scripts/one_off/_gated_run.sh 24 biel-field-ms-r2-lane$LANE bash "$0" $LANE __inner ;;
esac
