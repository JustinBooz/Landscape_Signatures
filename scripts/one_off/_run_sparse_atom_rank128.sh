#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> v2_data/logs/sparse_atom_rank128.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
BASE=graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
previous=
while [[ -z "$previous" ]]; do
  for iteration in $(seq 12 -1 0); do
    c=$BASE/full_k64_iter${iteration}/complete.json
    if [[ -s "$c" ]]; then
      good=$($PY - "$c" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))['residual_relative'] <= .01))
PY
)
      if [[ "$good" == 1 ]]; then
        previous=$BASE/full_k64_iter${iteration}/rayleigh.npz
        break
      fi
    fi
  done
  if [[ -n "$previous" ]]; then break; fi
  systemctl --user is-active --quiet sparse-atom-full-spectrum-converge-20260925.service || {
    echo 'Rank-64 search did not converge; rank expansion cannot start'; exit 1;
  }
  sleep 60
done
"$PY" scripts/one_off/sparse_atom_expand_rung.py --previous "$previous" --rank 128
for iteration in $(seq 0 12); do
  if [[ "$iteration" -gt 0 ]]; then
    prev=$((iteration-1))
    residual=$($PY - "$BASE/full_k128_iter${prev}/complete.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['residual_relative'])
PY
)
    if $PY - "$residual" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) <= .01 else 1)
PY
    then
      echo "Rank-128 numerical subspace converged at iteration $prev, residual $residual"
      exit 0
    fi
  fi
  bash scripts/one_off/_gated_run.sh 45 sparse-atom-full-covariance "$PY" \
    scripts/one_off/sparse_atom_full_spectrum.py pass --rank 128 --iteration "$iteration"
done
echo 'Rank-128 numerical subspace did not converge within 13 full-data passes; no axis count accepted'
exit 1
