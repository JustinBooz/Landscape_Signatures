#!/usr/bin/env bash
# GPU part of the moments recovery; runs ONLY inside _gpu_slot.sh (CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES, MLAXES_CARD
# set by the slot). Resumes the moments accumulation from its verified checkpoints with a retry loop:
#   - crash-type exit codes only (139 SIGSEGV, 134 SIGABRT, 135 SIGBUS) are retried, up to MAX_ATTEMPTS;
#   - two consecutive crashes without checkpoint progress stop the loop (a deterministic failure, not contention);
#   - the host side runs on ONE BLAS thread, pinned to the performance cores (this machine has segfaulted under
#     concurrent BLAS-heavy lanes: rc 139 at 15:35 beside an 8-thread CPU job; memory note of 2026-06-08 / 09-06).
# The card stays held across retries; the stage's own receipt is verified before the script returns 0.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=${GEN:-mlaxes_20261002}
[ -n "${MLAXES_CARD:-}" ] && [ "${CUDA_VISIBLE_DEVICES:-}" = "$MLAXES_CARD" ] && [ "${CUDA_DEVICE_ORDER:-}" = PCI_BUS_ID ] || { echo "run only through _gpu_slot.sh"; exit 64; }
OUT=$(cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -c "from explanatory_axes.multilevel import config as C; print(C.generation('$GEN').out)")
LOG=$R/v2_data/logs/${GEN}_moments.log; RC=$OUT/rc; mkdir -p "$RC"
PCORES=${PCORES:-0-7,16,17}; MAX_ATTEMPTS=${MAX_ATTEMPTS:-5}; RETRY_PAUSE=${RETRY_PAUSE:-60}
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
say(){ echo "[moments-gpu $GEN card$MLAXES_CARD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
progress(){ # units already safe on disk: 100000 per completed pass (pass.json) + the units of each live checkpoint
  if [ -n "${MLAXES_TEST_PROGRESS_FILE:-}" ]; then cat "$MLAXES_TEST_PROGRESS_FILE"; return; fi
  $PY - "$OUT" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
roots = [out, json.load(open(os.path.join(out, 'resolved_config.json')))['numerics']['dirs']['fast']]
n = 0
for r in roots:
    n += 100000 * len(glob.glob(os.path.join(r, 'moments', '*', '*', 'pass.json')))
    for c in glob.glob(os.path.join(r, 'moments', '*', '*', 'ckpt', 'ckpt.json')):
        try:
            n += int(json.load(open(c))['n_units'])
        except Exception:
            pass
print(n)
EOF
}
run_once(){ # the gated stage; MLAXES_TEST_CMD replaces it in a dry run of the loop
  if [ -n "${MLAXES_TEST_CMD:-}" ]; then bash -c "$MLAXES_TEST_CMD"; return $?; fi
  ( cd $R/graph_pipeline && /usr/bin/time -f "moments.accumulate peak RSS %M KB, %e s" -a -o "$LOG" \
      taskset -c "$PCORES" bash $R/scripts/one_off/_gated_run.sh "${GATE_ACCUMULATE:-24}" "mlaxes-$GEN-moments.accumulate" \
      $PY -u -m explanatory_axes.multilevel.cli moments --part accumulate --gen "$GEN" --device cuda --card "$MLAXES_CARD" --threads 1 >> "$LOG" 2>&1 )
}
nvidia-smi -i "$MLAXES_CARD" --query-gpu=name,memory.used,memory.total --format=csv,noheader | while read -r l; do say "card: $l"; done
rcf=$RC/moments.accumulate.rc; attempt=0; stuck=0; before=$(progress)
while :; do
  attempt=$((attempt + 1)); rm -f "$rcf"
  say "moments.accumulate attempt $attempt (units safe on disk: $before; host threads 1, cores $PCORES)"
  run_once; rc=$?
  echo $rc > "$rcf"; after=$(progress); say "moments.accumulate attempt $attempt rc=$rc (units safe on disk: $after)"
  [ $rc = 0 ] && break
  case $rc in
    139|134|135)
      if [ "$after" = "$before" ]; then stuck=$((stuck + 1)); else stuck=0; fi
      [ $stuck -ge 2 ] && { say "two crashes without checkpoint progress: deterministic failure, stop"; exit $rc; }
      [ $attempt -ge "$MAX_ATTEMPTS" ] && { say "crashed $attempt times: stop"; exit $rc; }
      before=$after; say "crash-type exit; resuming from the last verified checkpoint in $RETRY_PAUSE s"; sleep "$RETRY_PAUSE";;
    *) say "non-crash failure rc=$rc: stop"; exit $rc;;
  esac
done
if [ -z "${MLAXES_TEST_CMD:-}" ]; then
  ( cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -m explanatory_axes.multilevel.cli verify moments.accumulate --gen "$GEN" >> "$LOG" 2>&1 ) || { say "moments.accumulate: verify FAILED"; echo 9 > "$rcf"; exit 9; }
fi
say "moments.accumulate: verified after $attempt attempt(s); GPU part done"
