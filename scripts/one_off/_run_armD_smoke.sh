#!/usr/bin/env bash
# Arm D cost smoke: a two-shard native token dataset (region dictionary; the atoms are an input only) and ONE epoch of the full
# condition at 1,089 cells on card 1, to measure the per-epoch cost before any full arm-D run is considered.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_armD.log; OUT=/media/jubooz/DISK_3/biel_native33/tokens_native_smoke_region8
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore   # card 0: card 1 is full (dictionary fit + arm-B hold-out)
say(){ echo "[armD-smoke $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
say "dataset: 2 shards"; cd $R && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python graph_pipeline/attention_lane/native33/tokens_native.py --dict region8 --out $OUT --device cuda --limit-shards 2 >> "$LOG" 2>&1 || { say "dataset failed"; exit 1; }
say "one epoch, full condition, 1,089 cells"; cd $PM && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m eval2.run_experiment2 --root $R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929 --tokens $OUT --out $R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_armD_smoke_20261001 --city biel --seed 20260930 --epochs 1 --device cuda --population city --conditions full --holdouts '' >> "$LOG" 2>&1; rc=$?
say "smoke rc=$rc"; exit $rc
