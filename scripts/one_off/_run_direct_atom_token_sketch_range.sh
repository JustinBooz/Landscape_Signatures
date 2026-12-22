#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
BEGIN=${1:?begin}; END=${2:?end}
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 SETTLE_S=45
exec >> "v2_data/logs/direct_atom_token_sketch_range_${BEGIN}_${END}.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 18 "direct-atom-token-range-${BEGIN}" "$PY" scripts/one_off/direct_atom_token_sketch_range.py "$BEGIN" "$END"
