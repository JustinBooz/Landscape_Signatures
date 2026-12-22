#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> v2_data/logs/sparse_atom_full_spectrum_converge.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
BASE=graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925
READY=$BASE/full_k64_iter0/complete.json
while [[ ! -s "$READY" ]]; do
  systemctl --user is-active --quiet sparse-atom-full-spectrum-20260925.service || {
    echo 'Initial full-corpus covariance pass stopped before completion'; exit 1;
  }
  sleep 45
done
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
for iteration in $(seq 1 12); do
  prev=$((iteration-1))
  residual=$($PY - "$BASE/full_k64_iter${prev}/complete.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['residual_relative'])
PY
)
  if $PY - "$residual" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) <= .01 else 1)
PY
  then
    echo "Rank-64 numerical subspace converged at iteration $prev, residual $residual"
    exit 0
  fi
  echo "Continuing full-corpus rank-search rung 64: iteration $iteration, prior residual $residual"
  bash scripts/one_off/_gated_run.sh 35 sparse-atom-full-covariance "$PY" \
    scripts/one_off/sparse_atom_full_spectrum.py pass --rank 64 --iteration "$iteration"
done
echo 'Rank-64 numerical subspace has not converged after 12 additional full-data passes; no axis count accepted'
exit 1
