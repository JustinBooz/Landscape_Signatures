#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> v2_data/logs/direct_atom_token_rerank.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
SKETCH=graph_pipeline/outputs_v2_vitl_direct_atom_token_v1_20260925/complete.json
CANDIDATES=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/MASKAWARE_KNN_READY.marker
while [[ ! -s "$SKETCH" || ! -s "$CANDIDATES" ]]; do
  if [[ ! -s "$SKETCH" ]]; then
    systemctl --user is-active --quiet direct-atom-token-sketch-20260925.service || {
      echo 'Token sketch stopped before completion'; exit 1;
    }
  fi
  if [[ ! -s "$CANDIDATES" ]]; then
    systemctl --user is-active --quiet atom-field-fast-chain-20260925.service || {
      echo 'Candidate kNN stopped before completion'; exit 1;
    }
  fi
  sleep 45
done
bash scripts/one_off/_gated_run.sh 28 direct-atom-token-rerank "$PY" scripts/one_off/direct_atom_token_rerank.py run
