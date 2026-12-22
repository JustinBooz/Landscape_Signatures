#!/usr/bin/env bash
# Cross-city transfer (registration §Q3): apply the models trained on <from_city> unchanged to <to_city>, beside <to_city>-trained
# baselines of the same variants. Usage: _run_place_exp1_transfer_20260930.sh <from_city> <to_city> <pci_card> [variants]
set -uo pipefail
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
FROM=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp1_$1_U8E8_20260930; OUT=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp1_$2_from_$1_U8E8_20260930
LOG=$R/v2_data/logs/place_exp1_transfer_$1_to_$2.log; V=${4:-full,composition_only}
[ -f "$FROM/summary.json" ] || { echo "source experiment $FROM not complete"; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$3 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd "$PM" && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python run_experiment1.py --root "$ROOTDIR" --out "$OUT" --city "$2" --device cuda --population city --variants "$V" --frozen-from "$FROM" >> "$LOG" 2>&1; rc=$?
echo "[transfer $(date '+%m-%d %H:%M:%S')] rc=$rc" >> "$LOG"; exit $rc
