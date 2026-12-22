#!/usr/bin/env bash
# External-evidence sweep (DECISIONS 2026-09-27 17:40): for every layer, once its membership store exists, compare every region
# level (1-km ladder 10 bandwidths x K 2-200 on 256 and 1,024 directions; adaptive 500-m lattice at every support level; per-image
# graph partitions) and the matched K = number of categories; rebuild the results table after each layer. Light CPU job (a few GB).
set -u
cd "$(dirname "$0")/../.."
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; S=scripts/one_off/external_evidence_tests.py
O=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence; LOG=v2_data/logs/external_evidence_sweep.log
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for layer in stl_types stl_naturraum biogeo_6 biogeo_12 opal_main opal_sub agroscope_agri fribourg_types klek_be zug_poly zug_map; do
  if [ -f "$O/$layer/sweep.json" ]; then echo "sweep $layer exists, skip" >> "$LOG"; continue; fi
  while [ ! -f "$O/$layer/assign.json" ]; do sleep 30; done
  echo "sweep $layer start $(date -Is)" >> "$LOG"
  $P $S sweep --layer "$layer" >> "$LOG" 2>&1 || { echo "sweep $layer FAILED $(date -Is)" >> "$LOG"; continue; }
  $P $S index >> "$LOG" 2>&1
  echo "sweep $layer done $(date -Is)" >> "$LOG"
done
echo "sweep all layers complete $(date -Is)" >> "$LOG"
