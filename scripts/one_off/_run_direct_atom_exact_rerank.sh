#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> v2_data/logs/direct_atom_exact_rerank.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
SELF=/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/self_complete.json
FOOTPRINT=graph_pipeline/outputs_v2_vitl_direct_atom_token_v1_20260925/mask_only_complete.json
CANDIDATES=graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/MASKAWARE_KNN_READY.marker
while [[ ! -s "$SELF" || ! -s "$FOOTPRINT" || ! -s "$CANDIDATES" ]]; do
  if [[ ! -s "$SELF" ]]; then
    systemctl --user is-active --quiet direct-atom-self-energy-20260925.service || {
      echo 'Exact self-kernel job stopped before completion'; exit 1;
    }
  fi
  if [[ ! -s "$FOOTPRINT" ]]; then
    systemctl --user is-active --quiet direct-atom-mask-overlap-20260925.service || {
      echo 'Support footprint job stopped before completion'; exit 1;
    }
  fi
  if [[ ! -s "$CANDIDATES" ]]; then
    systemctl --user is-active --quiet atom-field-fast-chain-20260925.service || {
      echo 'Pooled candidate search stopped before completion'; exit 1;
    }
  fi
  sleep 45
done
bash scripts/one_off/_gated_run.sh 20 direct-atom-exact-prepare "$PY" scripts/one_off/direct_atom_exact_parallel.py prepare
bash scripts/one_off/_gated_run.sh 55 direct-atom-exact-rerank /usr/bin/bash scripts/one_off/_execute_direct_atom_exact_workers.sh
