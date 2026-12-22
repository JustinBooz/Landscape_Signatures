#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$PWD/graph_pipeline
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 SETTLE_S=5
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16 MLAXES_THREADS=16
export GEO_LARGE_LOCAL=1
export GEO_LARGE_RESULT_ROOTS=/media/jubooz/Data_1/cloud_axis_structure_20261006/cloud_recovery_h4wyfp8p2yx8dn/fine_20261006:/media/jubooz/Data_1/cloud_axis_structure_20261005
export MLAXES_GEO_HOURS=48
export MLAXES_TRANCHE_JOINT=none
export MLAXES_GEO_STORAGE_RESERVE_GIB=20   # release bulk redirected to DISK_1/Data_1 (17:13); EXTERNAL_1 holds only records
export MLAXES_TWO_COMPONENT=1
export MLAXES_CALIBRATE_PRIMARY_ONLY=1
export MLAXES_DEFER_PLACE_CALIBRATION=1
export MLAXES_ROOT_CAP_GB=600            # out-cap accounting follows symlinks (~250 GB apparent, 48 GB real); free-space reserve + watchers protect the disk   # user 21:10 'Ok defer it': place-error envelopes in the addendum   # user 2026-10-07 20:33: 'finish the primary. I need that as a minimum deliverable. queue the rest to start after it finishes'          # two-component release instrument (user 16:32); adapter mlaxes_local2048_two_component_20261007.py          # bounded analysis of available candidates (user 15:58); joint trials deferred
unset MLAXES_GEO_CLOUD_CONFIG
# 2026-10-10 (Claude): local_extensions to completion with the local_fast engine (user 15:10 'Finish it', 15:11 'Can you speed it up
# somehow?', 15:56 'Edit + re-certify' / 'Reformulate'; DECISIONS). Environment above copied verbatim from supervisor v9.
# No hour cap: the 12 h was resources.Tranche's default. Card 0 runs the stage (the 5090 has faulted twice in this stage's passes:
# fits now resume per pass and completed contexts are reused, so a relaunch loses at most one pass); card 1 runs
# mlaxes_local2048_local_worker_20261010.py (its own unit). The report is rerun after the stage completes.
export MLAXES_LOCAL_HOURS=100000
export MLAXES_LOCAL_BATCH=1024 MLAXES_LOCAL_CONFIG_BATCH=256 MLAXES_LOCAL_OVERSAMPLE=24
export MLAXES_LOCAL_THETA_DIR=/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_theta MLAXES_LOCAL_THETA_CAP_GB=400
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUTR=/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007
TS=$(date +%Y%m%d-%H%M%S); mkdir -p $OUTR/receipts/superseded_$TS
for st in local_extensions report; do if [ -f $OUTR/receipts/$st.done.json ]; then mv $OUTR/receipts/$st.done.json $OUTR/receipts/superseded_$TS/; fi; done
if [ -f $OUTR/release/local.json ]; then mv $OUTR/release/local.json $OUTR/receipts/superseded_$TS/local.json; fi
progress() { /usr/bin/grep -rl --include='*.json' '"converged": true' $OUTR/release/local 2>/dev/null | wc -l; }
fails=0; last=$(progress)
while true; do
  "$PY" -m explanatory_axes.multilevel.certify_release --verify
  echo "[$(date -Iseconds)] START local_extensions (local_fast; converged fit records so far: $last)"
  if bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-local_extensions" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py local_extensions; then
    echo "[$(date -Iseconds)] COMPLETE local_extensions"; break
  fi
  now=$(progress); if [ "$now" -gt "$last" ]; then fails=0; else fails=$((fails+1)); fi; last=$now
  echo "[$(date -Iseconds)] local_extensions exited non-zero; converged fit records $now; consecutive attempts without progress: $fails"
  if [ $fails -ge 3 ]; then echo "[$(date -Iseconds)] STOPPED: three attempts without progress"; exit 1; fi
  sleep 60
done
"$PY" -m explanatory_axes.multilevel.certify_release --verify
echo "[$(date -Iseconds)] START report (rerun)"
bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-report" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py report
echo "[$(date -Iseconds)] COMPLETE report (rerun)"
echo "[$(date -Iseconds)] ALL QUEUED WORK COMPLETE (local_extensions finished with local_fast)"
