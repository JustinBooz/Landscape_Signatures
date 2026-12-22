#!/usr/bin/env bash
# Experiment 2 first pass on Biel (registration v2/place_representation_experiment2_registration_20260930.md §4): one seed, nine
# conditions, three provider hold-outs, on the shared token cache of the verified city generation. Usage: <pci_card>
set -uo pipefail
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
TOK=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/tokens_scene_graph_cities_U8E8_20260929
OUT=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_U8E8_20260930; LOG=$R/v2_data/logs/place_exp2_biel.log
python3 - "$ROOTDIR" <<'PY' || { echo "city substrate not verified; refusing" | tee -a "$LOG"; exit 2; }
import json,sys; v=json.load(open(sys.argv[1]+'/verify_complete.json')); assert v['complete'] and v['rows_covered']==243517 and v.get('bad_count',0)==0, v
PY
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONWARNINGS=ignore
cd "$PM" && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m eval2.run_experiment2 --root "$ROOTDIR" --tokens "$TOK" --out "$OUT" --city biel --seed 20260930 --epochs 25 --device cuda --population city --reevaluate --refit-heads >> "$LOG" 2>&1; rc=$?
echo "[exp2 $(date '+%m-%d %H:%M:%S')] rc=$rc" >> "$LOG"; exit $rc
