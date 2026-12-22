#!/usr/bin/env bash
# Local 2048 release supervisor, 24 h tranche (user 2026-10-07 13:09). Same sequence and certification steps as
# _run_mlaxes_local2048_release_20261007.sh (Codex); differences: the tranche runner (mlaxes_local2048_stage_t24_20261007.py),
# 16 threads, MLAXES_GEO_HOURS=48 (a resource tranche sized so the budget never interrupts the planned ~20 h stage; the
# scientific tranche is the adapter's), and this log. Launched with ManagedOOMPreference=avoid; the sidecar is the OOM victim.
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
"$PY" -m explanatory_axes.multilevel.certify_release --verify
bash scripts/one_off/_gated_run.sh 8 mlaxes-local2048-geography-cert "$PY" -m explanatory_axes.multilevel.certify_geography
for stage in geographic_fit production_fit calibrate final_test freeze corpus_score place_estimates local_extensions report; do   # characterize: owned by the 4090 rerun (stage lock); its partial receipt stands meanwhile
  "$PY" -m explanatory_axes.multilevel.certify_release --verify
  echo "[$(date -Iseconds)] START $stage"
  bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-$stage" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py "$stage"
  echo "[$(date -Iseconds)] COMPLETE $stage"
done
echo "[$(date -Iseconds)] RELEASE SEQUENCE COMPLETE"; touch /media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/RELEASE_COMPLETE.marker
# Queued behind the release (user 20:36): calibration of the three fallback models as a separately versioned addendum (new files only;
# receipts and freeze untouched), reusing any dataset shards the 4090 pre-computed meanwhile.
echo "[$(date -Iseconds)] START fallback_calibration_addendum"
bash scripts/one_off/_gated_run.sh 48 mlaxes-local2048-fallback-addendum "$PY" -u scripts/one_off/mlaxes_local2048_fallback_calibration_addendum_20261008.py
echo "[$(date -Iseconds)] COMPLETE fallback_calibration_addendum"
# The 5090 helps the confirmatory characterization after the fallback calibration (user 2026-10-09 16:55). It works as a worker in
# the same stage directory, top-down from axis 127, until it reaches the axis the 4090 main process (bottom-up) is on; the main
# process then reuses the worker's head files, confirms all 128 axes once and writes the characterize receipt.
echo "[$(date -Iseconds)] START characterize_worker_5090"
MLAXES_CHARACTERIZE_WORKER=w5090 MLAXES_STAGE_LOCK=characterize-w5090 MLAXES_FORCE_STAGE=characterize MLAXES_CHARACTERIZE_AXES=0-127 \
MLAXES_VOCAB_MIN_SUPPORT=50 MLAXES_NEWTON_SOLVER=1 MLAXES_NAMING_HOURS=240 \
  bash scripts/one_off/_gated_run.sh 30 mlaxes-local2048-characterize-w5090 "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py characterize
echo "[$(date -Iseconds)] COMPLETE characterize_worker_5090"
echo "[$(date -Iseconds)] waiting for the 4090 main characterization (confirmation + receipt)"
while systemctl --user is-active --quiet mlaxes-local2048-characterize-leading-20261009.service; do sleep 300; done
echo "[$(date -Iseconds)] main characterization ended"
# Rerun of local_extensions (its first run closed partial at the hard-coded 64 GiB reserve with nothing fitted) and of the report:
# after the characterization (user 16:55: the 5090 goes to the characterization first). Partial receipts are moved aside, never deleted.
TS=$(date +%Y%m%d-%H%M%S); OUTR=/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007; mkdir -p $OUTR/receipts/superseded_$TS
for st in local_extensions report; do [ -f $OUTR/receipts/$st.done.json ] && mv $OUTR/receipts/$st.done.json $OUTR/receipts/superseded_$TS/; done
[ -f $OUTR/release/local.json ] && mv $OUTR/release/local.json $OUTR/receipts/superseded_$TS/local.json
for stage in local_extensions report; do
  "$PY" -m explanatory_axes.multilevel.certify_release --verify
  echo "[$(date -Iseconds)] START $stage (rerun)"
  bash scripts/one_off/_gated_run.sh 64 "mlaxes-local2048-$stage" "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py "$stage"
  echo "[$(date -Iseconds)] COMPLETE $stage (rerun)"
done
echo "[$(date -Iseconds)] ALL QUEUED WORK COMPLETE"
