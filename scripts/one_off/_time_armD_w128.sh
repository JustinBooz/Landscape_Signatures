#!/usr/bin/env bash
# Arm D's training cost at width 128 (registration Addendum 7: the cost goes to the user with the width table before any arm D run),
# measured on card 0 once the width diagnostic's plain run has released it: one epoch at width 128, then one at width 64 as a same-
# conditions reference; nothing is trained beyond that and no model is kept.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s2.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say(){ echo "[timeD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
until [ -f $PMO/w128_biel_B_20261002/main/patterns_groups_v2.json ] || /usr/bin/grep -q "w128 arm B: patterns-groups rc!=0\|w128 arm B training rc=[1-9]" $LOG || ! systemctl --user is-active --quiet biel-width2; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for d in 128 64; do
  say "arm D, width $d, one epoch on card 0"
  ( cd $PM && $PY -u -m eval2.time_condition --root $R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929 --tokens $OUT/tokens_native_biel33 --partition-run $PMO/s1b_biel_D_20261002 --rows-file $OUT/matched_rows_30000.txt --d $d --epochs 1 --device cuda --out $PMO/armD_timing_w${d}_20261002.json >> "$LOG" 2>&1 ); say "arm D width $d timing rc=$?"
done
say "ARM D TIMING DONE"
