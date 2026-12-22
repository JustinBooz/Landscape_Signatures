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
# 2026-10-10 (Claude): close the held local_extensions rerun through its own tranche boundary, then rerun the report so its receipt
# verifies (the 14:56 report-only run failed verify: receipt lacks upstream local_extensions). MLAXES_LOCAL_HOURS=1.9 is below the
# 6,854 s already charged, so local.py's first budget.check raises its Boundary: no claims are frozen (claims.json is written only
# without a boundary), the ledger and converged fits stay, and a later run with a larger MLAXES_LOCAL_HOURS resumes (Tranche continuation).
# Measured cost (why): global rank-1 content control at relative residual 0.139 after 4 passes of ~21 min (card 0); the converged local
# rank-1 fit needed 49 passes; non-converged fits restart from zero after any interruption; 966 registered tests x rank ladder.
export MLAXES_LOCAL_HOURS=1.9
"$PY" -m explanatory_axes.multilevel.certify_release --verify
echo "[$(date -Iseconds)] START local_extensions (closed at its tranche boundary: MLAXES_LOCAL_HOURS=1.9)"
bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-local_extensions" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py local_extensions
echo "[$(date -Iseconds)] COMPLETE local_extensions (partial)"
"$PY" -m explanatory_axes.multilevel.certify_release --verify
echo "[$(date -Iseconds)] START report (rerun)"
bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-report" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py report
echo "[$(date -Iseconds)] COMPLETE report (rerun)"
echo "[$(date -Iseconds)] ALL QUEUED WORK COMPLETE (local_extensions partial at its boundary; resumable)"
