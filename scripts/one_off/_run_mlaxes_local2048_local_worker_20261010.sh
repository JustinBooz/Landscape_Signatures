#!/usr/bin/env bash
# Second-card worker of local_extensions (Claude, 2026-10-10): global configuration controls, then rank-1/2 local fits from the last
# context backwards, with the stage's engine and paths (mlaxes_local2048_local_worker_20261010.py). Relaunched while it makes progress.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=$PWD/graph_pipeline CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MLAXES_THREADS=8
export MLAXES_LOCAL_BATCH=1024 MLAXES_LOCAL_CONFIG_BATCH=256 MLAXES_LOCAL_OVERSAMPLE=24
export MLAXES_LOCAL_THETA_DIR=/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_theta MLAXES_LOCAL_THETA_CAP_GB=400
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUTR=/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007
progress() { /usr/bin/grep -rl --include='*.json' '"converged": true' $OUTR/release/local 2>/dev/null | wc -l; }
fails=0; last=$(progress)
while true; do
  echo "[$(date -Iseconds)] START local worker (card 1)"
  if "$PY" -u scripts/one_off/mlaxes_local2048_local_worker_20261010.py; then echo "[$(date -Iseconds)] local worker finished"; exit 0; fi
  now=$(progress); if [ "$now" -gt "$last" ]; then fails=0; else fails=$((fails+1)); fi; last=$now
  echo "[$(date -Iseconds)] local worker exited non-zero; attempts without progress: $fails"
  if [ $fails -ge 3 ]; then echo "[$(date -Iseconds)] worker STOPPED: three attempts without progress"; exit 1; fi
  sleep 60
done
