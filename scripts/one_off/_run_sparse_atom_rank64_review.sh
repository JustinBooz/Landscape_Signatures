#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=60
exec >> v2_data/logs/sparse_atom_rank64_review.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
BASE=graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
fit=
while [[ -z "$fit" ]]; do
  for iteration in $(seq 12 -1 0); do
    c=$BASE/full_k64_iter${iteration}/complete.json
    if [[ -s "$c" ]]; then
      good=$($PY - "$c" <<'PY'
import json,sys
print(int(json.load(open(sys.argv[1]))['residual_relative'] <= .01))
PY
)
      if [[ "$good" == 1 ]]; then
        fit=$BASE/full_k64_iter${iteration}/rayleigh.npz
        break
      fi
    fi
  done
  if [[ -n "$fit" ]]; then break; fi
  systemctl --user is-active --quiet sparse-atom-full-spectrum-converge-20260925.service || {
    echo 'Rank-64 full atom-space search did not converge'; exit 1;
  }
  sleep 60
done
bash scripts/one_off/_gated_run.sh 35 sparse-atom-axis-source-transfer "$PY" \
  scripts/one_off/sparse_atom_axis_source_transfer.py --fit "$fit"
bash scripts/one_off/_gated_run.sh 35 sparse-atom-axis-poles "$PY" \
  scripts/one_off/sparse_atom_axis_poles.py --fit "$fit"
name=$(basename "$(dirname "$fit")")
candidates=$BASE/pole_candidates_${name}.json
bash scripts/one_off/_gated_run.sh 20 sparse-atom-axis-photo-review "$PY" \
  scripts/one_off/render_sparse_atom_axis_poles.py --candidates "$candidates"
echo "Rank-64 sparse atom axis review ready $(date -Is): $fit"
