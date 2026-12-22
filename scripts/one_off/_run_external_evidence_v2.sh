#!/usr/bin/env bash
# External-evidence per-layer chain, v2 (2026-09-27 17:46): replaces _run_external_evidence.sh for the remaining layers. The
# steps are light (< 2 GB: a 100-m raster, two manifest columns, 24k cells), so they no longer enter the memory gate, whose
# 300-s settle lock made every 12-s step cost five minutes. Resumable: assign / tests / render are skipped where their
# receipts exist; the results table is rebuilt after each layer.
set -u
cd "$(dirname "$0")/../.."
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; S=scripts/one_off/external_evidence_tests.py
O=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence; LOG=v2_data/logs/external_evidence.log
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
for layer in stl_types stl_naturraum biogeo_6 biogeo_12 opal_main opal_sub agroscope_agri fribourg_types klek_be zug_poly zug_map; do
  if [ -f "$O/$layer/render_complete.json" ]; then echo "layer $layer already rendered, skip" >> "$LOG"; continue; fi
  echo "layer $layer start (v2 driver) $(date -Is)" >> "$LOG"
  if [ ! -f "$O/$layer/assign.json" ]; then $P $S assign --layer "$layer" >> "$LOG" 2>&1 || { echo "assign $layer FAILED $(date -Is)" >> "$LOG"; continue; }; fi
  if [ ! -f "$O/$layer/tests.json" ]; then $P $S tests --layer "$layer" >> "$LOG" 2>&1 || { echo "tests $layer FAILED $(date -Is)" >> "$LOG"; continue; }; fi
  $P $S render --layer "$layer" >> "$LOG" 2>&1 || { echo "render $layer FAILED $(date -Is)" >> "$LOG"; continue; }
  $P $S index >> "$LOG" 2>&1
  echo "layer $layer done $(date -Is)" >> "$LOG"
done
$P $S index >> "$LOG" 2>&1
echo "layers complete $(date -Is)" >> "$LOG"
