#!/usr/bin/env bash
# Cross-arm contrast A vs B on the identical 30,000 rows: waits for arm B's main summary, runs the common-target probe (CPU) and the
# side-by-side of the grid-free measures. Through the memory-gated queue (the probe re-encodes both arms: ~15 GB).
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_arms.log
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
until [ -f $B/main/summary.json ] && [ -f $B/main/paired_differences_refit.json ]; do sleep 120; done
echo "[contrast $(date '+%m-%d %H:%M:%S')] arm B main complete; common-target probe + contrast A vs B" >> "$LOG"
cd $PM && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m eval2.common_targets --root $ROOTDIR --tokens8 $PMO/tokens_scene_graph_cities_U8E8_20260929 --rows-file /media/jubooz/DISK_3/biel_native33/matched_rows_30000.txt --out $PMO/arm_contrast_AB_common_targets_20261001.json --arm A=$A:$PMO/tokens_scene_graph_cities_U8E8_20260929 --arm B=$B:$PMO/tokens_native33_cells11_region8_20260930 --device cpu >> "$LOG" 2>&1; rc=$?
echo "[contrast $(date '+%m-%d %H:%M:%S')] common targets rc=$rc" >> "$LOG"
PYTHONWARNINGS=ignore /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m eval2.arm_contrast --arm A=$A --arm B=$B --common $PMO/arm_contrast_AB_common_targets_20261001.json --out $R/v2/arm_contrast_AB_20261001 >> "$LOG" 2>&1; echo "[contrast $(date '+%m-%d %H:%M:%S')] contrast rc=$?" >> "$LOG"
