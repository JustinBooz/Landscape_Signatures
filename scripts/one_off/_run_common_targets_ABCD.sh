#!/usr/bin/env bash
# Four-arm common targets (8 x 8 + 33 x 33) after common_targets.py learned to read arm D's memory-mapped dataset (02:01); the
# contrast itself is rerun by _run_refits_CD.sh once arms C and D carry their refit margins.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_armD.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; C=$PMO/exp2_biel_cells11_biel33_20260930; D=$PMO/exp2_biel_native33_biel33_20261001
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[common-ABCD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
say "common targets over A, B, C, D (cpu)"
( cd $PM && /usr/bin/time -f "common_targets ABCD peak RSS %M KB, %e s" -a -o "$LOG" $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_ABCD_common_targets_20261001.json --arm A=$A:$TA --arm B=$B:$TB --arm C=$C:$TC --arm D=$D:$TD --device cpu >> "$LOG" 2>&1 ); say "common targets rc=$?"
