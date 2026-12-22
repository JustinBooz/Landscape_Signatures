#!/usr/bin/env bash
# Multilevel landscape axes, segment "prep" (CPU; contract "Queue and GPU use"): inventory -> partitions -> subsets.
# Each stage enters the RAM gate (_gated_run.sh <GB> ...), writes <out>/rc/<stage>.rc, and the next stage starts only
# when that rc is 0 AND `cli verify <stage>` passes (never on a marker alone). A stage whose rc is 0 and whose receipt
# still verifies is skipped on relaunch (resume). GEN selects the generation (default mlaxes_20261002; mlaxes_smoke for
# the smoke). Threads are capped beside the Biel jobs.
# Launch: systemd-run --user --unit mlaxes-20261002-prep -p ManagedOOMPreference=avoid \
#           --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_prep.sh
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=${GEN:-mlaxes_20261002}
OUT=$(cd $R/graph_pipeline && $PY -c "from explanatory_axes.multilevel import config as C; print(C.generation('$GEN').out)")
LOG=$R/v2_data/logs/${GEN}_prep.log; RC=$OUT/rc; mkdir -p "$RC"
export OMP_NUM_THREADS=${THREADS:-8} MKL_NUM_THREADS=${THREADS:-8} OPENBLAS_NUM_THREADS=${THREADS:-8} NUMBA_NUM_THREADS=${THREADS:-8}
export CUDA_VISIBLE_DEVICES="" PYTHONWARNINGS=ignore MLAXES_UNIT=${MLAXES_UNIT:-mlaxes-20261002-prep}
say(){ echo "[prep $GEN $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
cli(){ ( cd $R/graph_pipeline && $PY -u -m explanatory_axes.multilevel.cli "$@" --gen "$GEN" ); }
stage(){ # name gate_GB [extra cli args]
  local name=$1 need=$2; shift 2; local rcf=$RC/$name.rc
  if [ -f "$rcf" ] && [ "$(cat "$rcf")" = 0 ] && cli verify "$name" >> "$LOG" 2>&1; then say "$name: verified receipt present, skipped"; return 0; fi
  rm -f "$rcf"; say "$name: queued (gate ${need} GB)"
  ( cd $R/graph_pipeline && /usr/bin/time -f "$name peak RSS %M KB, %e s" -a -o "$LOG" \
      bash $R/scripts/one_off/_gated_run.sh "$need" "mlaxes-$GEN-$name" $PY -u -m explanatory_axes.multilevel.cli "$name" --gen "$GEN" --threads "${THREADS:-8}" "$@" >> "$LOG" 2>&1 )
  local rc=$?; echo $rc > "$rcf"; say "$name rc=$rc"; [ $rc = 0 ] || return $rc
  cli verify "$name" >> "$LOG" 2>&1 || { say "$name: verify FAILED"; echo 9 > "$rcf"; return 9; }
  say "$name: verified"
}
say "segment start (out $OUT)"
stage inventory "${GATE_INVENTORY:-40}" && stage partitions "${GATE_PARTITIONS:-24}" && stage subsets "${GATE_SUBSETS:-16}"
rc=$?; say "PREP DONE rc=$rc"; exit $rc
