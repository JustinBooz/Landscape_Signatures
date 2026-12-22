#!/usr/bin/env bash
# Item 3 (directive 2026-10-01 10:49): provider predictability and pattern survival across providers on the three finished main runs; CPU;
# waits for the items-2/5 unit so the post-hoc stages run one at a time.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_arms.log
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=/media/jubooz/DISK_3/biel_native33/matched_rows_30000.txt
say(){ echo "[posthoc3 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
until ! systemctl --user is-active --quiet biel-posthoc-items25; do sleep 60; done
cd $PM
for spec in "8x8|$PMO/exp2_biel_U8E8_20260930|$PMO/tokens_scene_graph_cities_U8E8_20260929|" "armA|$PMO/exp2_biel_armA_rows30000_20261001|$PMO/tokens_scene_graph_cities_U8E8_20260929|--rows-file $ROWS" "armB|$PMO/exp2_biel_cells11_region8_20260930|$PMO/tokens_native33_cells11_region8_20260930|--rows-file $ROWS"; do
  IFS='|' read -r label run tok rowsarg <<< "$spec"; say "$label: provider signal"
  $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run --city biel --seed 20260930 --device cpu --population city $rowsarg --provider-signal --holdouts '' --accept-unbound --accept-code-change "directive 2026-10-01 item 3: post-hoc provider-signal stage, evaluation code only" >> "$LOG" 2>&1 || say "$label: rc!=0"
done
say "item 3 post-hoc done"
