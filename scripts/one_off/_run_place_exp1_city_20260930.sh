#!/usr/bin/env bash
# Experiment 1 (registered 2026-09-30 00:49; Goal 10) on one city, one card, through the memory gate.
# Usage: _run_place_exp1_city_20260930.sh <city> <pci_card> [extra args to run_experiment1.py]
set -uo pipefail
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
OUT=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp1_$1_U8E8_20260930; LOG=$R/v2_data/logs/place_exp1_$1.log
say(){ echo "[exp1 $1 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
python3 - "$ROOTDIR" <<'PY' || { echo "city substrate not verified; refusing"; exit 2; }
import json,sys; v=json.load(open(sys.argv[1]+'/verify_complete.json')); assert v['complete'] and v['rows_covered']==243517 and v.get('bad_count',0)==0, v
PY
CITY=$1; CARD=$2; shift 2                                   # capture before shifting (2026-09-30 11:50: the first launch passed an empty city)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd "$PM" && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python run_experiment1.py --root "$ROOTDIR" --out "$OUT" --city "$CITY" --device cuda --population city "$@" >> "$LOG" 2>&1; rc=$?
echo "[exp1 $(date '+%m-%d %H:%M:%S')] rc=$rc" >> "$LOG"; exit $rc
