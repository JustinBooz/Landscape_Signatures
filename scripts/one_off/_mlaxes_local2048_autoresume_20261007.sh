#!/usr/bin/env bash
# Auto-resume of the local 2048 release (24 h tranche) after a reboot: launches the two transient units exactly as
# Claude launched them on 2026-10-07 15:35 IF they are not active (idempotent; never a duplicate controller). Enabled as
# the persistent user service mlaxes-local2048-autoresume.service (Linger=yes). Disable it when the release completes:
#   systemctl --user disable --now mlaxes-local2048-autoresume.service
set -u
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
sleep 90                                                    # mounts, GPUs, network
# User pause (2026-10-09): if the machine boots while paused, re-arm the resume for the recorded time and do nothing now.
PAUSE=/home/jubooz/landscape_signatures/v2_data/handoffs/MLAXES_PAUSED_UNTIL
if [ -f "$PAUSE" ] && [ "$(date -d "$(cat $PAUSE)" +%s)" -gt "$(date +%s)" ]; then
  systemd-run --user --unit mlaxes-local2048-resume-timer --on-calendar="$(cat $PAUSE)" /bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_mlaxes_local2048_resume_after_pause_20261009.sh
  echo "[$(date -Iseconds)] autoresume: paused until $(cat $PAUSE); resume timer re-armed"; exit 0
fi
exec /bin/bash /home/jubooz/landscape_signatures/scripts/one_off/_mlaxes_local2048_resume_after_pause_20261009.sh
for d in /media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007 /media/jubooz/Data_1/mlaxes_local2048_release_20261007; do
  [ -d "$d" ] || { echo "[$(date -Iseconds)] autoresume: $d not mounted; not launching"; exit 0; }
done
/usr/bin/grep -aq "ALL QUEUED WORK COMPLETE" /home/jubooz/landscape_signatures/v2_data/logs/mlaxes_local2048_release_t24_20261007.log && { echo "all queued work complete; nothing to resume"; exit 0; }
LOGM=$PWD/v2_data/logs/mlaxes_local2048_release_t24_20261007.log
LOGS=$PWD/v2_data/logs/mlaxes_local2048_sidecar_20261007.log
if ! systemctl --user is-active --quiet mlaxes-local2048-release-t24-20261007.service; then
  echo "[$(date -Iseconds)] AUTORESUME after reboot (booted $(uptime -s))" >> "$LOGM"
  systemd-run --user --unit mlaxes-local2048-release-t24-20261007 -p ManagedOOMPreference=avoid \
    -p StandardOutput=append:$LOGM -p StandardError=append:$LOGM --working-directory=$PWD \
    /bin/bash scripts/one_off/_run_mlaxes_local2048_release_t24i_20261007.sh
fi
if false; then   # sidecar retired 2026-10-07 16:4x: joint trials off the critical path
  systemd-run --user --unit mlaxes-local2048-sidecar-20261007 -p MemoryMax=48G -p OOMScoreAdjust=500 \
    -p StandardOutput=append:$LOGS -p StandardError=append:$LOGS --working-directory=$PWD \
    --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=SETTLE_S=5 \
    --setenv=OMP_NUM_THREADS=6 --setenv=MKL_NUM_THREADS=6 --setenv=OPENBLAS_NUM_THREADS=6 --setenv=MLAXES_THREADS=6 \
    --setenv=PYTHONPATH=$PWD/graph_pipeline \
    /bin/bash scripts/one_off/_gated_run.sh 40 mlaxes-local2048-sidecar "$PY" -u scripts/one_off/mlaxes_local2048_sidecar_20261007.py
fi
echo "[$(date -Iseconds)] autoresume: done"
