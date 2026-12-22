#!/usr/bin/env bash
# Multilevel landscape axes, segment "bench" (contract "Queue and GPU use"; DECISIONS 2026-10-02 11:32 reading): waits for
# prep (subsets rc 0 + verify), then takes ONE card through _gpu_slot.sh any (after that card's Biel S1b arms have written
# S1_RC and it has been idle 10 minutes) for: known-answer check on the card -> moments accumulation -> benchmark; the card
# is released at once; then the eigendecompositions and ladders (moments --part spectra) run on CPU through the RAM gate.
# Every stage writes <out>/rc/<stage>.rc; the next requires rc 0 and `cli verify`.
# Launch: systemd-run --user --unit mlaxes-20261002-bench -p ManagedOOMPreference=avoid \
#           --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_bench.sh
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=${GEN:-mlaxes_20261002}
OUT=$(cd $R/graph_pipeline && $PY -c "from explanatory_axes.multilevel import config as C; print(C.generation('$GEN').out)")
LOG=$R/v2_data/logs/${GEN}_bench.log; RC=$OUT/rc; mkdir -p "$RC"
export PYTHONWARNINGS=ignore MLAXES_UNIT=${MLAXES_UNIT:-mlaxes-20261002-bench}
say(){ echo "[bench $GEN $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
cli(){ ( cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -u -m explanatory_axes.multilevel.cli "$@" --gen "$GEN" ); }
say "waiting for prep (subsets rc 0 and a valid receipt)"
PREP_UNIT=${PREP_UNIT:-mlaxes-20261002-prep}      # PREP_UNIT=none: prep is not a unit (e.g. a smoke run by hand)
until [ -f "$RC/subsets.rc" ]; do
  if [ "$PREP_UNIT" != none ] && ! systemctl --user is-active --quiet "$PREP_UNIT" && [ ! -f "$RC/subsets.rc" ]; then
    say "prep unit $PREP_UNIT ended without subsets.rc; stop"; exit 2; fi
  sleep 60
done
[ "$(cat "$RC/subsets.rc")" = 0 ] && cli verify subsets >> "$LOG" 2>&1 || { say "prep did not finish cleanly (subsets rc $(cat "$RC/subsets.rc")); stop"; exit 2; }
if [ -f "$RC/benchmark.rc" ] && [ "$(cat "$RC/benchmark.rc")" = 0 ] && cli verify benchmark >> "$LOG" 2>&1; then
  say "GPU part already complete (benchmark verified)"
else
  say "GPU part: requesting one card (any) through _gpu_slot.sh"
  GEN=$GEN bash $R/scripts/one_off/_gpu_slot.sh any "mlaxes-$GEN-bench" bash $R/scripts/one_off/_run_mlaxes_20261002_bench_gpu.sh
  rc=$?; say "GPU part rc=$rc (card released)"; [ $rc = 0 ] || exit $rc
fi
name=moments.spectra; rcf=$RC/$name.rc
if [ -f "$rcf" ] && [ "$(cat "$rcf")" = 0 ] && cli verify $name >> "$LOG" 2>&1; then say "$name: verified receipt present"; exit 0; fi
rm -f "$rcf"; say "$name: queued on CPU (gate ${GATE_SPECTRA:-56} GB)"
( cd $R/graph_pipeline && export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${THREADS:-12} MKL_NUM_THREADS=${THREADS:-12} OPENBLAS_NUM_THREADS=${THREADS:-12} && \
  /usr/bin/time -f "$name peak RSS %M KB, %e s" -a -o "$LOG" bash $R/scripts/one_off/_gated_run.sh "${GATE_SPECTRA:-56}" "mlaxes-$GEN-spectra" \
    $PY -u -m explanatory_axes.multilevel.cli moments --part spectra --gen "$GEN" --threads "${THREADS:-12}" >> "$LOG" 2>&1 )
rc=$?; echo $rc > "$rcf"; say "$name rc=$rc"; [ $rc = 0 ] || exit $rc
cli verify $name >> "$LOG" 2>&1 || { say "$name: verify FAILED"; echo 9 > "$rcf"; exit 9; }
say "BENCH SEGMENT DONE"
