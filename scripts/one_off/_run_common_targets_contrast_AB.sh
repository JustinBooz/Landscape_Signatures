#!/usr/bin/env bash
# Item 4 final stage after the re-scoring (both arms carry record identities since 12:00): common targets at 8 x 8 + 33 x 33 and the
# identical-record contrast. The 12:00 attempt was oom-killed while co-scheduled with the arm-B hold-out's pattern stage, so this one
# waits for that unit to end and records its own peak memory.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_arms.log
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=/media/jubooz/DISK_3/biel_native33/matched_rows_30000.txt
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930
say(){ echo "[contrast $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
until ! systemctl --user is-active --quiet biel-exp2-armB4; do sleep 60; done
say "arm-B hold-outs ended; common targets (8x8 + 33x33), avail $(free -g | awk 'NR==2{print $7}') GB"
cd $PM
/usr/bin/time -f "common_targets peak RSS %M KB, %e s" -a -o "$LOG" $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store /media/jubooz/DISK_3/biel_native33/tokens --out $PMO/arm_contrast_AB_common_targets_20261001.json --arm A=$A:$TA --arm B=$B:$TB --device cpu >> "$LOG" 2>&1; say "common targets rc=$?"
$PY -m eval2.arm_contrast --arm A=$A --arm B=$B --common $PMO/arm_contrast_AB_common_targets_20261001.json --out $R/v2/arm_contrast_AB_20261001 >> "$LOG" 2>&1; say "contrast rc=$?"
