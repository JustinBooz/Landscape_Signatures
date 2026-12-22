#!/usr/bin/env bash
# Recurring-pattern stage on the finished experiment-2 runs (main + finished hold-outs): saved partition + saved full model; card $1.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
TOK=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/tokens_scene_graph_cities_U8E8_20260929
OUT=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_U8E8_20260930; LOG=$R/v2_data/logs/place_exp2_biel.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
cd "$PM" && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m eval2.run_experiment2 --root "$ROOTDIR" --tokens "$TOK" --out "$OUT" --city biel --seed 20260930 --device cuda --population city --patterns-only --holdouts apple,google,mapillary_expansion >> "$LOG" 2>&1; rc=$?
echo "[exp2-patterns $(date '+%m-%d %H:%M:%S')] rc=$rc" >> "$LOG"; exit $rc
