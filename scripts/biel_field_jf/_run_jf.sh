#!/usr/bin/env bash
# Biel joint visual / geographic field (engineering 2026-10-21): SUBSTANTIVE local run. NOT EXECUTED: production needs a separate user authorisation.
#   bash scripts/biel_field_jf/_run_jf.sh A     lane A (4090): cell store (immutable once built), inputs, then campaign folds 0, 1, 3 of the recipe plan
#   bash scripts/biel_field_jf/_run_jf.sh B     lane B (5090): campaign folds 2, 4, the descriptive protocol (C, C_free, C_weak), export, examples
# (adapted from the accepted generation's driver scripts/biel_field_sc/_run_sc.sh; that file is bound and unchanged)
# Release semantics (the r3 driver's, this generation's plan):
#  * ONE plan (`biel_field_jf.py plan --lane X`, from the recipe) is executed here and checked by `verify`; lines are required or optional
#  * every attempt is recorded in logs/outcomes_<lane>.jsonl; a failed REQUIRED stage skips the rest of its protocol group (a failed setup
#    stage skips the lane); optional stages are attempted and reported, never counted as required
#  * the lane is DONE only if no required stage failed in this invocation, the deadline was not reached AND `verify` passes on the artefacts
#    themselves; otherwise lane_<X>.failed (exit 1, or 3 = deadline). Stale markers move to logs/stale/ at start; nothing reads markers.
#  * ONE persisted 24 h deadline (budget.json, written once at the first lane start, read by every invocation, retry and lane): fits stop at a
#    checkpoint and evaluations before a new part when it passes (exit 3, resumable, never marked successful); extending it is an explicit edit
#  * retries resume from checkpoints / completed parts (ATTEMPTS per stage); a card is owned by the shared UUID flock + a live busy check
#  * the final step (pooled acceptance + production receipt) runs under a lock when every lane in LANES verifies; final.done is only a hint:
#    `verify-final` authenticates the whole final bundle (the pooled verdict recomputed, the production receipt, final.done's digests); a
#    marker whose bundle does not verify is retired to logs/stale/ and finalisation is redone (fits are never retrained), under the same deadline
# Refuses to start while an earlier Biel production unit is active. Each lane enters the shared memory gate. Cards: the shared UUID lock files
# v2_data/.biel_field_gpu_<UUID>.lock (the convention every local lane uses, including the national lane's admission), taken per card stage
# and released between stages, plus a live no-compute-process check and a host-memory floor (HOST_MIN_GB) under the lock; an unavailable
# card is retried, never pre-empted. Overridable for the failure-injection tests only: PY, CLI, OUT, REC, LANES, RECEIPT_CMD, ATTEMPTS,
# RETRY_SLEEP, SC_TEST=1 (no gate, no unit check), DEVICE=cpu (no card), LOCKD (lock folder), NVSMI, SYSTEMCTL (probe commands), CARDN.
# A card stage is never admitted while a national unit (gp-*, active or activating) addresses the lane's card ('--card <CARDN>'): the
# national lane's own admission is non-blocking, so a held Biel lock would refuse its dispatch (user ruling 2026-10-21 14:29: the national
# training has priority); a failed probe counts as busy.
# Generation binding (review r4, R4-1): GEN (required) names the immutable engineering generation; before ANY stage the lane refuses (exit 2)
# unless certification_jf validates it (source manifest matching the files on disk, its recipe copy equal to REC, every certification
# reference present, digest-bound and passing). The default production receipt is written with --certify $GEN. BOUNDED_OK=1 (engineering
# finalisation integration only; the launch wrapper refuses it) verifies lanes / pooled verdict / final bundle in bounded mode, and only then
# may CERT_EXCLUDE name references the integration itself produces.
# Finalisation (R4-3): the persisted budget is re-read before the pooled verdict, before and after the receipt and by verify-final --mark
# (which refuses to mark once it has passed); the receipt runs under the stall watchdog and a FINAL_TIMEOUT_S bound. A deadline or a failed
# receipt leaves logs/final_incomplete.json (exit 3 = deadline, 1 = failure) and no final.done; valid outputs stay, and a later invocation
# redoes only the finalisation (completed stages are re-entered to verify, never retrained) after an explicit, authorised budget extension.
# DEVICE_EVAL (default cpu): device of the cells, inputs, pairs, weight selection, evaluation, pooled, export and examples stages; lambda,
# pretraining and fits take the card (generation r2: the export runs on the CPU, where it was measured at production size).
set -u
LANE=${1:?lane: A | B}; R=/home/jubooz/landscape_signatures
PY=${PY:-/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python}; CLI=${CLI:-$R/scripts/biel_field_jf/biel_field_jf.py}
OUT=${OUT:-/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED}; REC=${REC:-$R/config/biel_field_jf_recipe_20261021.json}; LANES=${LANES:-A B}
GEN=${GEN:-}; BOUNDED_OK=${BOUNDED_OK:-0}; CERT_EXCLUDE=${CERT_EXCLUDE:-}; CERTPY=${CERTPY:-$R/scripts/biel_field_jf/certification_jf.py}; FINAL_TIMEOUT_S=${FINAL_TIMEOUT_S:-7200}
BV=""; [ "$BOUNDED_OK" = 1 ] && BV="--bounded-ok"
RECEIPT_CMD=${RECEIPT_CMD:-"$PY $R/scripts/biel_field_jf/write_receipt_jf.py --out $OUT --recipe $REC --certify $GEN --production $BV${CERT_EXCLUDE:+ --exclude $CERT_EXCLUDE}"}; HOST_MIN_GB=${HOST_MIN_GB:-24}
DEADLINE_H=${DEADLINE_H:-24}; ATTEMPTS=${ATTEMPTS:-3}; RETRY_SLEEP=${RETRY_SLEEP:-90}; DEVICE=${DEVICE:-cuda}; DEVICE_EVAL=${DEVICE_EVAL:-cpu}; SC_TEST=${SC_TEST:-0}; STALL_S=${STALL_S:-1800}
U4090=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310; U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef; LOCKD=${LOCKD:-$R/v2_data}; NVSMI=${NVSMI:-nvidia-smi}; SYSTEMCTL=${SYSTEMCTL:-systemctl}
case $LANE in A) CARD=${CARD:-$U4090}; CARDN=${CARDN:-4090};; B) CARD=${CARD:-$U5090}; CARDN=${CARDN:-5090};; *) echo "lane A | B" >&2; exit 2;; esac
if [ "${SHOW_CONFIG:-0}" = 1 ]; then echo "GEN=$GEN"; echo "RECEIPT_CMD=$RECEIPT_CMD"; exit 0; fi   # resolution check (launch preflight, battery): creates nothing
mkdir -p $OUT/logs/stale; LOG=$OUT/logs/lane_$LANE.log; OUTC=$OUT/logs/outcomes_$LANE.jsonl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
if [ "$DEVICE" = cuda ]; then export CUDA_VISIBLE_DEVICES=$CARD; else export CUDA_VISIBLE_DEVICES=; fi
say(){ echo "[jf/$LANE $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
outcome(){ printf '{"time": "%s", "lane": "%s", "kind": "%s", "group": "%s", "stage": "%s", "result": "%s", "rc": %s, "attempt": %s, "args": "%s"}\n' "$(date -Iseconds)" "$LANE" "$1" "$2" "$3" "$4" "$5" "$6" "$7" >> $OUTC; }
deadline(){ $PY $CLI budget --out $OUT --recipe $REC --hours $DEADLINE_H < /dev/null | $PY -c 'import json,sys; print(int(json.load(sys.stdin)["deadline_unix"]))'; }
national_on(){ local u units; units=$($SYSTEMCTL --user list-units --type=service --state=active,activating --no-legend --plain 'gp-*') || { echo "(systemctl probe failed)"; return 0; }
               for u in $(echo "$units" | awk '{print $1}'); do case $u in *slice-anchor*) continue;; esac
                 $SYSTEMCTL --user show -p ExecStart "$u" | /usr/bin/grep -q -- "--card $CARDN" && { echo "$u"; return 0; }; done; return 1; }
own_card(){ [ "${1:-$DEVICE}" = cuda ] || return 0; local nu; nu=$(national_on) && { say "national unit $nu addresses card $CARDN: not admitted"; return 2; }
            exec 8>"$LOCKD/.biel_field_gpu_${CARD}.lock"; flock -w 14400 8 || { say "could not own card $CARD within 4 h"; return 2; }
            nu=$(national_on) && { say "national unit $nu addresses card $CARDN (under the lock): not admitted"; flock -u 8; return 2; }
            local apps; apps=$($NVSMI --query-compute-apps=gpu_uuid --format=csv,noheader) || { say "nvidia-smi probe failed: card not admitted"; flock -u 8; return 2; }
            if echo "$apps" | /usr/bin/grep -q "$CARD"; then say "card $CARD busy"; flock -u 8; return 2; fi
            local av; av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$av" -ge "$HOST_MIN_GB" ] || { say "host memory ${av} GiB < ${HOST_MIN_GB}: card not admitted"; flock -u 8; return 2; }; }
release_card(){ [ "${1:-$DEVICE}" = cuda ] && flock -u 8 2>/dev/null; return 0; }
gen_check(){   # before any stage: the bound generation must validate (exit 2 refuses the lane before compute)
  [ -n "$GEN" ] || { say "refused: no engineering generation bound (GEN); nothing started"; return 2; }
  [ -z "$CERT_EXCLUDE" ] || [ "$BOUNDED_OK" = 1 ] || { say "refused: CERT_EXCLUDE is for the bounded finalisation integration only"; return 2; }
  $PY $CERTPY --gen "$GEN" --recipe $REC ${CERT_EXCLUDE:+--exclude $CERT_EXCLUDE} < /dev/null >> $LOG 2>&1 || { say "refused: generation $GEN does not validate (see the log); nothing started"; return 2; }
  say "generation bound: $GEN (certification validated${CERT_EXCLUDE:+; excluded for the integration: $CERT_EXCLUDE})"; }
past_deadline(){ local d; d=$(deadline) || return 0; [ "$(date +%s)" -ge "$d" ]; }
incomplete(){ printf '{"time": "%s", "lane": "%s", "reason": "%s", "rc": %s}\n' "$(date -Iseconds)" "$LANE" "$1" "$2" > $OUT/logs/final_incomplete.json; say "FINAL INCOMPLETE ($1): no final.done; valid outputs kept (finalisation resumes after an explicit extension or a fix)"; exit $2; }
# stall watchdog: a stage whose output stays silent for STALL_S seconds is stopped (TERM, then KILL) and counts as a failed attempt (rc 124);
# the retry resumes from its last checkpoint / completed parts. Fits checkpoint and log every 300 s and evaluations log every part.
watched(){ local out=$OUT/logs/stage_$LANE.out pid t; : > $out; "$@" < /dev/null >> $out 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do sleep ${WATCH_SLEEP:-2}; t=$(( $(date +%s) - $(stat -c %Y $out) ))
    if [ $t -gt $STALL_S ] && kill -0 $pid 2>/dev/null; then say "STALL: no output for ${t}s; stopping pid $pid (the retry resumes from checkpoints)"; kill $pid; sleep 10; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; cat $out >> $LOG; return 124; fi
  done; wait $pid; local rc=$?; cat $out >> $LOG; return $rc; }
run_stage(){ local kind=$1 group=$2 st=$3; shift 3; local a rc dl dev=$DEVICE extra=""
  case $st in cells|inputs|pairs|select|evaluate|pooled|export|examples|plan|verify) dev=$DEVICE_EVAL;; esac
  for a in $(seq 1 $ATTEMPTS); do
    dl=$(deadline) || { say "budget unreadable"; outcome $kind $group $st budget_error 1 $a "$*"; return 1; }
    if [ "$(date +%s)" -ge "$dl" ]; then say "deadline reached before: $st $*"; outcome $kind $group $st deadline 3 $a "$*"; return 3; fi
    if own_card $dev; then
      say "start ($kind, attempt $a, $dev): $st $*"; watched $PY -u $CLI $st "$@" $extra --recipe $REC --out $OUT --device $dev --deadline-unix $dl; rc=$?; release_card $dev
      say "rc=$rc: $st $*"
      case $rc in 0) outcome $kind $group $st ok 0 $a "$*"; return 0;; 3) outcome $kind $group $st deadline 3 $a "$*"; return 3;; *) outcome $kind $group $st failed $rc $a "$*";; esac
    else outcome $kind $group $st card_unavailable 2 $a "$*"; fi
    sleep $RETRY_SLEEP
  done; say "FAILED $ATTEMPTS attempts ($kind): $st $*"; return 1; }
final_step(){ (
  flock -w 7200 9 || { say "final lock not obtained"; exit 1; }
  gen_check || exit 2
  for l in $LANES; do $PY $CLI verify --lane $l --out $OUT --recipe $REC $BV < /dev/null >> $LOG 2>&1 || { say "final step waits: lane $l does not verify yet"; exit 0; }; done
  if [ -f $OUT/logs/final.done ]; then
    if $PY $CLI verify-final --out $OUT --recipe $REC $BV < /dev/null >> $LOG 2>&1; then say "final step already complete (final bundle verified)"; exit 0; fi
    mv $OUT/logs/final.done $OUT/logs/stale/final.done.$(date +%s); say "final.done did not verify against the final bundle: finalisation is redone (fits are not retrained)"
  fi
  run_stage required final pooled $BV; rc=$?; [ $rc = 3 ] && incomplete "deadline reached before the pooled verdict" 3; [ $rc = 0 ] || incomplete "pooled verdict failed" 1
  past_deadline && incomplete "deadline reached before the receipt (the pooled verdict exists)" 3
  dl=$(deadline) || incomplete "budget unreadable before receipt" 1
  remain=$((dl - $(date +%s))); [ "$remain" -gt 0 ] || incomplete "deadline before receipt" 3
  [ "$remain" -gt "$FINAL_TIMEOUT_S" ] && remain=$FINAL_TIMEOUT_S
  say "receipt: $RECEIPT_CMD"; watched timeout --kill-after=10 "$remain" bash -c "$RECEIPT_CMD"; rc=$?
  past_deadline && incomplete "deadline reached during the receipt" 3
  [ $rc = 0 ] || incomplete "receipt failed or stalled (rc $rc; it re-verifies every lane and the pooled verdict)" 1
  past_deadline && incomplete "deadline reached during the receipt (the receipt exists; the bundle is not marked)" 3
  dl=$(deadline) || incomplete "budget unreadable before final marking" 1
  $PY $CLI verify-final --mark --out $OUT --recipe $REC $BV --deadline-unix $dl < /dev/null >> $LOG 2>&1; rc=$?
  [ $rc = 3 ] && incomplete "deadline reached before final marking" 3; [ $rc = 0 ] || incomplete "the final bundle does not verify" 1
  rm -f $OUT/logs/final_incomplete.json; say "FINAL DONE: pooled verdict + receipt written and the final bundle verified" ) 9>$OUT/.final.lock; }
lane(){
  if [ "$SC_TEST" != 1 ]; then for u in biel-field-ms-r3-production-A biel-field-ms-r3-production-B biel-field-sc-production-A biel-field-sc-production-B; do systemctl --user is-active --quiet $u.service && { say "refused: earlier Biel unit $u is active"; exit 2; }; done; fi
  gen_check || exit 2
  for f in lane_$LANE.done lane_$LANE.failed verify_$LANE.json; do [ -e $OUT/logs/$f ] && mv $OUT/logs/$f $OUT/logs/stale/$f.$(date +%s); done
  if [ -f $OUT/logs/final.done ] && ! $PY $CLI verify-final --out $OUT --recipe $REC $BV < /dev/null >> $LOG 2>&1; then   # a hint whose final bundle does not verify is retired at once
    mv $OUT/logs/final.done $OUT/logs/stale/final.done.$(date +%s) 2>/dev/null && say "retired a final.done whose final bundle does not verify"; fi
  dl=$(deadline) || { say "budget unreadable"; exit 1; }; say "lane $LANE start (device $DEVICE${CUDA_VISIBLE_DEVICES:+ card $CUDA_VISIBLE_DEVICES}; deadline $(date -d @$dl '+%m-%d %H:%M'))"
  if [ $LANE != A ]; then   # lane A writes the input identity first
    until [ -f $OUT/inputs/identity.json ]; do
      [ -f $OUT/logs/lane_A.failed ] && { say "lane A failed before writing the inputs"; echo "lane A setup failed" > $OUT/logs/lane_$LANE.failed; exit 1; }
      [ "$(date +%s)" -ge "$dl" ] && { say "deadline while waiting for inputs"; echo deadline > $OUT/logs/lane_$LANE.failed; exit 3; }; sleep ${WAIT_SLEEP:-60}; done
  fi
  local failed=" " hit=0 req_fail=0 n=0 kind group st rest rc plan_file=$OUT/logs/plan_$LANE.txt
  $PY $CLI plan --lane $LANE --recipe $REC --out $OUT < /dev/null > "$plan_file.tmp" 2>> "$LOG" || { say "execution plan refused"; echo "execution plan refused" > $OUT/logs/lane_$LANE.failed; return 1; }
  [ -s "$plan_file.tmp" ] || { say "execution plan empty"; echo "execution plan empty" > $OUT/logs/lane_$LANE.failed; return 1; }
  mv "$plan_file.tmp" "$plan_file"
  while read -r -u 3 kind group st rest; do
    n=$((n + 1))
    if [ $hit = 1 ]; then outcome $kind $group $st skipped_deadline 3 0 "$rest"; continue; fi
    if [[ "$failed" == *" setup "* || "$failed" == *" $group "* ]]; then say "skip ($kind; group $group failed): $st $rest"; outcome $kind $group $st skipped_group_failed 1 0 "$rest"; continue; fi
    run_stage $kind $group $st $rest; rc=$?
    if [ $rc = 3 ]; then hit=1; continue; fi
    if [ $rc != 0 ]; then
      if [ $kind = required ]; then failed="$failed$group "; req_fail=1; say "REQUIRED stage failed: $st $rest (group $group skipped from here)"; else say "optional stage failed (reported): $st $rest"; fi
    fi
  done 3< "$plan_file"
  $PY $CLI verify --lane $LANE --out $OUT --recipe $REC $BV < /dev/null >> $LOG 2>&1; vrc=$?
  if [ $n -gt 0 ] && [ $req_fail = 0 ] && [ $hit = 0 ] && [ $vrc = 0 ]; then
    sha256sum $OUT/logs/verify_$LANE.json > $OUT/logs/lane_$LANE.done; say "LANE $LANE DONE (verified; $n plan lines)"; final_step; exit $?
  fi
  why="plan lines $n; required failures $req_fail; deadline $hit; verify rc $vrc"; echo "$why" > $OUT/logs/lane_$LANE.failed; say "LANE $LANE NOT DONE: $why"
  [ $hit = 1 ] && exit 3; exit 1; }
case ${2:-outer} in
  __inner) lane ;;
  outer)   [ "$SC_TEST" = 1 ] && { lane; exit $?; }; exec bash scripts/one_off/_gated_run.sh 24 biel-field-jf-lane$LANE bash "$0" $LANE __inner ;;
esac
