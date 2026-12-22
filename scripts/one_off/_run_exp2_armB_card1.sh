#!/usr/bin/env bash
# Arm B (11 x 11 pooled cells, existing region dictionary) corrected evaluation on card 1 beside the dictionary fit, so it does not
# queue behind arm A on card 0; same seed and rows as arm A; the arms driver skips it when its summary exists.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; LOG=$R/v2_data/logs/biel_native33_arms.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
cd $PM && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $PMO/tokens_native33_cells11_region8_20260930 --out $PMO/exp2_biel_cells11_region8_20260930 --city biel --seed 20260930 --epochs 25 --device cuda --population city --refit-heads --rows-file /media/jubooz/DISK_3/biel_native33/matched_rows_30000.txt >> "$LOG" 2>&1; rc=$?
echo "[native33-arms $(date '+%m-%d %H:%M:%S')] arm B (card 1) rc=$rc" >> "$LOG"; exit $rc
