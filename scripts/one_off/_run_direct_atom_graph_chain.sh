#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=90
exec >> v2_data/logs/direct_atom_graph_chain.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
READY=/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925/exact_rerank_complete.json
while [[ ! -s "$READY" ]]; do
  systemctl --user is-active --quiet direct-atom-exact-rerank-20260925.service || {
    echo 'Exact atom-token rerank stopped before completion'; exit 1;
  }
  sleep 45
done
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry
GRAPH=graph_snn_jaccard_k50_native127_atomtoken_exact.npz
mkdir -p /media/jubooz/DISK_1/v2_direct_atom_graph_20260925
if [[ ! -e "$OUT/$GRAPH" && ! -L "$OUT/$GRAPH.tmp.npz" ]]; then
  ln -s /media/jubooz/DISK_1/v2_direct_atom_graph_20260925/$GRAPH "$OUT/$GRAPH.tmp.npz"
fi
export LANDSCAPE_VARIANT=vitl_maskaware_regionmean_v2 REDUCTION_TAG=native127_atomtoken_exact REFERENCE_ONLY=1
cd graph_pipeline
bash ../scripts/one_off/_gated_run.sh 70 direct-atom-graph "$PY" s05_graph.py --k 50 --graph-types snn_jaccard
echo "Exact direct atom-token graph ready $(date -Is)" > "$OUT/DIRECT_ATOM_GRAPH_READY.marker"
bash ../scripts/one_off/_gated_run.sh 65 direct-atom-leiden "$PY" s06_leiden.py
echo "Exact direct atom-token Leiden ready $(date -Is)" > "$OUT/DIRECT_ATOM_LEIDEN_READY.marker"
