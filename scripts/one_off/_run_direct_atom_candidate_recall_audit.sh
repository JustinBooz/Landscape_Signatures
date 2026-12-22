#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=0 SETTLE_S=60
exec >> v2_data/logs/direct_atom_candidate_recall_audit.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
KN=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/MASKAWARE_KNN_READY.marker
SE=/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/self_complete.json
while [[ ! -s "$KN" || ! -s "$SE" ]]; do
  if [[ ! -s "$KN" ]]; then
    systemctl --user is-active --quiet atom-field-fast-chain-20260925.service || {
      echo 'Candidate index job stopped before completion'; exit 1;
    }
  fi
  if [[ ! -s "$SE" ]]; then
    systemctl --user is-active --quiet direct-atom-self-energy-20260925.service || {
      echo 'Exact self-energy job stopped before completion'; exit 1;
    }
  fi
  sleep 45
done
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
bash scripts/one_off/_gated_run.sh 30 direct-atom-candidate-recall "$PY" scripts/one_off/direct_atom_candidate_recall_audit.py run
