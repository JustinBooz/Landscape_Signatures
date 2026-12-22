#!/usr/bin/env bash
# Item 4 (directive 2026-10-01 10:49): re-score the withheld-relation probes of arms A and B with record identities (image, a, b) and both
# accuracies, then rerun the A-vs-B contrast on identical records with the 8 x 8 AND 33 x 33 common targets. CPU; gated queue.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_arms.log
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=/media/jubooz/DISK_3/biel_native33/matched_rows_30000.txt
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930
say(){ echo "[rescore $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
cd $PM
for arm in A B; do
  if [ $arm = A ]; then run=$A; tok=$TA; else run=$B; tok=$TB; fi
  say "arm $arm: relations re-scored with record identities"
  $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run --city biel --seed 20260930 --device cpu --population city --rows-file $ROWS --relations-only --holdouts '' --accept-unbound --accept-code-change "directive 2026-10-01 item 4: record identities and both accuracies on the relation probes; evaluation code only" >> "$LOG" 2>&1 || say "arm $arm: rescore rc!=0"
done
say "common targets (8x8 + 33x33) and contrast"
$PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store /media/jubooz/DISK_3/biel_native33/tokens --out $PMO/arm_contrast_AB_common_targets_20261001.json --arm A=$A:$TA --arm B=$B:$TB --device cpu >> "$LOG" 2>&1; say "common targets rc=$?"
$PY -m eval2.arm_contrast --arm A=$A --arm B=$B --common $PMO/arm_contrast_AB_common_targets_20261001.json --out $R/v2/arm_contrast_AB_20261001 >> "$LOG" 2>&1; say "contrast rc=$?"
