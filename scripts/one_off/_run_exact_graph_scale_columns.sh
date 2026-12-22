#!/usr/bin/env bash
# Per-scale columns once the sweep's labels are complete (CPU).
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 SETTLE_S=60 CUDA_VISIBLE_DEVICES=""
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=sketch2048_atomtoken_exact REFERENCE_ONLY=1
exec >> v2_data/logs/exact_graph_scale_sweep.log 2>&1
R=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/scale_sweep/runs.json
while ! ( [[ -s $R ]] && /usr/bin/grep -q '"complete": true' $R ); do sleep 120; done
echo "scale columns start $(date -Is)"
if bash scripts/one_off/_gated_run.sh 40 exact-graph-scale-columns /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/exact_graph_scale_columns.py run; then echo "scale columns done $(date -Is)"; else echo "scale columns FAILED rc=$? $(date -Is)"; fi
