#!/usr/bin/env bash
# Multilevel landscape axes, segment "moments" (recovery of the bench segment after its segfault of 2026-10-02 15:35):
#   1. one card through _gpu_slot.sh any -> _run_mlaxes_20261002_moments_gpu.sh (accumulation resumed from its verified
#      checkpoints, retry loop on crash-type exits, one host thread on the performance cores); the card is released;
#   2. the eigendecompositions and ladders (moments --part spectra) on CPU through the RAM gate, on the performance cores,
#      with the same retry rule (the stage resumes per eigendecomposition).
# The old-objective benchmark of the bench segment is not run here: the amended-path timing follows the amended engine
# (v2/multilevel_axis_amendment_20261002.md §6). Verified stages are skipped on relaunch.
# Launch: systemd-run --user --unit mlaxes-20261002-moments -p ManagedOOMPreference=avoid \
#           --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_moments.sh
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=${GEN:-mlaxes_20261002}
OUT=$(cd $R/graph_pipeline && $PY -c "from explanatory_axes.multilevel import config as C; print(C.generation('$GEN').out)")
LOG=$R/v2_data/logs/${GEN}_moments.log; RC=$OUT/rc; mkdir -p "$RC"
PCORES=${PCORES:-0-7,16,17}; SPECTRA_THREADS=${SPECTRA_THREADS:-10}; MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}
export PYTHONWARNINGS=ignore MLAXES_UNIT=${MLAXES_UNIT:-mlaxes-20261002-moments}
say(){ echo "[moments $GEN $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
verify(){ ( cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -m explanatory_axes.multilevel.cli verify "$1" --gen "$GEN" ) >> "$LOG" 2>&1; }
verify subsets || { say "subsets receipt does not verify; stop"; exit 2; }
if verify moments.accumulate; then
  say "moments.accumulate: verified receipt present, GPU part skipped"
else
  say "GPU part: requesting one card (any) through _gpu_slot.sh"
  GEN=$GEN bash $R/scripts/one_off/_gpu_slot.sh any "mlaxes-$GEN-moments" bash $R/scripts/one_off/_run_mlaxes_20261002_moments_gpu.sh
  rc=$?; say "GPU part rc=$rc (card released)"; [ $rc = 0 ] || exit $rc
fi
name=moments.spectra; rcf=$RC/$name.rc
if verify $name; then say "$name: verified receipt present"; say "MOMENTS SEGMENT DONE"; exit 0; fi
attempt=0
while :; do
  attempt=$((attempt + 1)); rm -f "$rcf"
  say "$name attempt $attempt on CPU (gate ${GATE_SPECTRA:-56} GB, $SPECTRA_THREADS threads on cores $PCORES)"
  ( cd $R/graph_pipeline && export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SPECTRA_THREADS MKL_NUM_THREADS=$SPECTRA_THREADS OPENBLAS_NUM_THREADS=$SPECTRA_THREADS && \
    /usr/bin/time -f "$name peak RSS %M KB, %e s" -a -o "$LOG" taskset -c "$PCORES" bash $R/scripts/one_off/_gated_run.sh "${GATE_SPECTRA:-56}" "mlaxes-$GEN-spectra" \
      $PY -u -m explanatory_axes.multilevel.cli moments --part spectra --gen "$GEN" --threads "$SPECTRA_THREADS" >> "$LOG" 2>&1 )
  rc=$?; echo $rc > "$rcf"; say "$name attempt $attempt rc=$rc"
  [ $rc = 0 ] && break
  case $rc in 139|134|135) [ $attempt -ge "$MAX_ATTEMPTS" ] && { say "crashed $attempt times: stop"; exit $rc; }; say "crash-type exit; retrying in 60 s (resumes per eigendecomposition)"; sleep 60;;
              *) say "non-crash failure rc=$rc: stop"; exit $rc;; esac
done
verify $name || { say "$name: verify FAILED"; echo 9 > "$rcf"; exit 9; }
say "MOMENTS SEGMENT DONE"
