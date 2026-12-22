#!/usr/bin/env bash
# Multilevel axes, beta = 0 development fit (amendment §5 step 2; search.run_development_fit), ONE card per unit; two units
# (card 1 and card 0, ruling 2026-10-02 10:42) work the same flock job board, so each trial is fitted once: card 0 runs the
# stage (cli development_fit: plans, works, writes the receipt), card 1 a worker (search worker: no stage lock, no receipt).
# Waits for moments.spectra and benchmark (rc 0 + verify), takes its card through _gpu_slot.sh (10 idle minutes), runs the
# stage with one host thread on the given cores, and resumes after a failure as long as trials keep finishing
# (stop after two consecutive failures without a new finished trial).
# Launch (per card):
#   systemd-run --user --unit mlaxes-20261002-devfit-c1 -p ManagedOOMPreference=avoid \
#     --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_devfit.sh 1 8-15 worker
#   systemd-run --user --unit mlaxes-20261002-devfit-c0 -p ManagedOOMPreference=avoid \
#     --working-directory=/home/jubooz/landscape_signatures bash scripts/one_off/_run_mlaxes_20261002_devfit.sh 0 0-7 coordinator
set -u
CARD=${1:?card}; CORES=${2:?cores}; ROLE=${3:?coordinator|worker}; THREADS=${THREADS:-8}
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=${GEN:-mlaxes_20261002}; MAX_ATTEMPTS=${MAX_ATTEMPTS:-20}; RETRY_PAUSE=${RETRY_PAUSE:-120}
OUT=$(cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -c "from explanatory_axes.multilevel import config as C; print(C.generation('$GEN').out)")
LOG=$R/v2_data/logs/${GEN}_devfit_c${CARD}.log; RC=$OUT/rc; mkdir -p "$RC"
say(){ echo "[devfit $GEN card$CARD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
cli(){ ( cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -u -m explanatory_axes.multilevel.cli "$@" --gen "$GEN" ); }
for s in moments.spectra benchmark; do
  say "waiting for $s (rc 0 and a valid receipt)"
  until [ -f "$RC/$s.rc" ]; do sleep 60; done
  [ "$(cat "$RC/$s.rc")" = 0 ] && cli verify $s >> "$LOG" 2>&1 || { say "$s did not finish cleanly (rc $(cat "$RC/$s.rc")); stop"; exit 2; }
done
# Predetermined starting-capacity trials are independent of the dependence pilot.
export GEN CARD CORES LOG ROLE THREADS
say "predetermined controls phase (no adaptive decisions)"
if (cd "$R/graph_pipeline" && "$PY" -m explanatory_axes.multilevel.predetermined --gen "$GEN" --card "$CARD" --check-complete); then
  say "all predetermined controls already recorded; no GPU reacquisition needed"
  pre_rc=0
else
GEN=$GEN bash "$R/scripts/one_off/_gpu_slot.sh" "$CARD" "mlaxes-$GEN-predetermined-c$CARD" bash -c '
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
  cd /home/jubooz/landscape_signatures/graph_pipeline
  taskset -c "$CORES" bash ../scripts/one_off/_gated_run.sh 24 "mlaxes-predetermined-c$MLAXES_CARD" \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m explanatory_axes.multilevel.predetermined \
    --gen "$GEN" --card "$MLAXES_CARD" --threads "$THREADS" --role "$ROLE" >> "$LOG" 2>&1'
pre_rc=$?
fi
[ "$pre_rc" = 0 ] || { say "predetermined phase failed rc=$pre_rc; checkpoints retained"; exit "$pre_rc"; }
for s in fidelity dependence; do
  say "waiting for $s before adaptive decisions"
  until [ -f "$RC/$s.rc" ]; do sleep 30; done
  [ "$(cat "$RC/$s.rc")" = 0 ] && cli verify "$s" >> "$LOG" 2>&1 || exit 2
done
done_trials(){ ls -d "$OUT"/trials/*/done.json 2>/dev/null | wc -l; }
export GEN CARD CORES LOG ROLE THREADS
attempt=0; stuck=0; before=$(done_trials)
while :; do
  attempt=$((attempt + 1))
  say "development_fit attempt $attempt (finished trials on disk: $before)"
  GEN=$GEN bash $R/scripts/one_off/_gpu_slot.sh "$CARD" "mlaxes-$GEN-devfit-c$CARD" bash -c '
    [ "${CUDA_VISIBLE_DEVICES:-}" = "$MLAXES_CARD" ] && [ "${CUDA_DEVICE_ORDER:-}" = PCI_BUS_ID ] || exit 64
    export PYTHONWARNINGS=ignore OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS
    if [ "$ROLE" = coordinator ]; then M=explanatory_axes.multilevel.cli; A="development_fit"; else M=explanatory_axes.multilevel.search; A="worker"; fi
    cd /home/jubooz/landscape_signatures/graph_pipeline && taskset -c "$CORES" bash ../scripts/one_off/_gated_run.sh "${GATE_DEVFIT:-24}" "mlaxes-$GEN-devfit-c$MLAXES_CARD" \
      /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m $M $A --gen "$GEN" \
      --device cuda --card "$MLAXES_CARD" --threads $THREADS >> "$LOG" 2>&1'
  rc=$?; after=$(done_trials); echo $rc > "$RC/development_fit.c$CARD.rc"
  say "development_fit attempt $attempt rc=$rc (finished trials on disk: $after)"
  [ $rc = 0 ] && break
  if [ "$after" = "$before" ]; then stuck=$((stuck + 1)); else stuck=0; fi
  [ $stuck -ge 2 ] && { say "two failures without a new finished trial: stop"; exit $rc; }
  [ $attempt -ge "$MAX_ATTEMPTS" ] && { say "failed $attempt times: stop"; exit $rc; }
  before=$after; say "resuming from the ledger in $RETRY_PAUSE s"; sleep "$RETRY_PAUSE"
done
say "development_fit: this card's process finished (rc 0)"
