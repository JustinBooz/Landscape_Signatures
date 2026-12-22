#!/usr/bin/env bash
# Resume after the user's 5-hour pause (2026-10-09 11:3x: "pause these jobs for 5 hours so i can use the cards for other things").
# Relaunches, if not active, exactly the two units that were stopped: the queued chain (supervisor v8) on card 0 and the
# confirmatory characterization (axes 0-127, vocabulary min support 50, GPU Newton) on card 1. Both resume from their
# checkpoints. Removes the pause marker. Idempotent.
set -u
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PAUSE=/home/jubooz/landscape_signatures/v2_data/handoffs/MLAXES_PAUSED_UNTIL
LOGM=$PWD/v2_data/logs/mlaxes_local2048_release_t24_20261007.log
LOGC=$PWD/v2_data/logs/mlaxes_local2048_characterize_leading_20261009.log
rm -f "$PAUSE"
# Both jobs read files on DISK_1 (view-score shards) and DISK_4 (fallback scratch); never start them with a disk missing.
for d in /media/jubooz/DISK_1 /media/jubooz/DISK_4 /media/jubooz/EXTERNAL_1 /media/jubooz/Data_1; do
  mountpoint -q "$d" || { echo "[$(date -Iseconds)] resume: $d is not mounted; nothing started"; exit 0; }
done
if ! /usr/bin/grep -aq "ALL QUEUED WORK COMPLETE" "$LOGM" && ! systemctl --user is-active --quiet mlaxes-local2048-release-t24-20261007.service; then
  systemctl --user reset-failed mlaxes-local2048-release-t24-20261007.service 2>/dev/null
  echo "[$(date -Iseconds)] RESUME after the user's 5 h pause (supervisor v8)" >> "$LOGM"
  systemd-run --user --unit mlaxes-local2048-release-t24-20261007 -p ManagedOOMPreference=avoid \
    -p StandardOutput=append:$LOGM -p StandardError=append:$LOGM --working-directory=$PWD \
    /bin/bash scripts/one_off/_run_mlaxes_local2048_release_t24i_20261007.sh
fi
if [ ! -f /media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/CHARACTERIZE_CANCELLED.json ] && ! systemctl --user is-active --quiet mlaxes-local2048-characterize-leading-20261009.service; then
  systemctl --user reset-failed mlaxes-local2048-characterize-leading-20261009.service 2>/dev/null
  echo "[$(date -Iseconds)] RESUME after the user's 5 h pause (axes 0-127, vocab50, newton; nuisance fits reused)" >> "$LOGC"
  systemd-run --user --unit mlaxes-local2048-characterize-leading-20261009 -p MemoryMax=60G -p OOMScoreAdjust=500 -p CPUWeight=100 \
    -p StandardOutput=append:$LOGC -p StandardError=append:$LOGC --working-directory=$PWD \
    --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=SETTLE_S=5 \
    --setenv=OMP_NUM_THREADS=8 --setenv=MKL_NUM_THREADS=8 --setenv=MLAXES_THREADS=8 \
    --setenv=GEO_LARGE_LOCAL=1 --setenv=MLAXES_GEO_HOURS=48 --setenv=MLAXES_TRANCHE_JOINT=none --setenv=MLAXES_TWO_COMPONENT=1 \
    --setenv=MLAXES_CALIBRATE_PRIMARY_ONLY=1 --setenv=MLAXES_DEFER_PLACE_CALIBRATION=1 --setenv=MLAXES_GEO_STORAGE_RESERVE_GIB=20 \
    --setenv=MLAXES_ROOT_CAP_GB=600 --setenv=MLAXES_CHARACTERIZE_AXES=0-127 --setenv=MLAXES_VOCAB_MIN_SUPPORT=50 \
    --setenv=MLAXES_NEWTON_SOLVER=1 --setenv=MLAXES_NAMING_HOURS=240 --setenv=MLAXES_FORCE_STAGE=characterize --setenv=PYTHONPATH=$PWD/graph_pipeline \
    /bin/bash scripts/one_off/_gated_run.sh 30 mlaxes-local2048-characterize-leading "$PY" -u scripts/one_off/mlaxes_local2048_stage_t24_20261007.py characterize
fi
echo "[$(date -Iseconds)] resume script done"
