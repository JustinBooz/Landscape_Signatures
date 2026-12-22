#!/usr/bin/env bash
# Release §3: local explanatory axes on the 4090. Pass 1 ran in context ranges of 200 (merged); passes 2-4 run over
# ALL contexts in one archive pass each with the float64 accumulators in host RAM (LOCAL_AXES_Z_ON_CPU=1).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 SETTLE_S=60 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LOCAL_AXES_Z_ON_CPU=1
exec >> v2_data/logs/local_axes.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/local_axes
echo "local axes (full-range, host accumulators) start $(date -Is)"
$PY scripts/one_off/local_axes_pass.py battery
[[ -s $G/algebra1_complete.json ]] || { echo "pass-1 products missing"; exit 1; }
for it in 2 3 4; do
  [[ -s $G/algebra${it}_complete.json ]] && continue
  bash scripts/one_off/_gated_run.sh 48 local-axes-pass$it "$PY" scripts/one_off/local_axes_pass.py pass --iter $it
  bash scripts/one_off/_gated_run.sh 48 local-axes-algebra$it "$PY" scripts/one_off/local_axes_pass.py algebra --iter $it
  echo "local axes pass $it done $(date -Is)"
done
bash scripts/one_off/_gated_run.sh 20 local-axes-report "$PY" scripts/one_off/local_axes_pass.py report
echo "local axes complete $(date -Is)"
