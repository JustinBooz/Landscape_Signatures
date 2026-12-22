#!/usr/bin/env bash
# Items 2 and 5 (directive 2026-10-01 10:49) on the finished main runs: independent-group pattern replication (3 seeds, control) and the
# information-loss probes, for the 8 x 8 full-set run, arm A (30,000 rows) and arm B. CPU; waits for the relation re-scoring unit.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_arms.log
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=/media/jubooz/DISK_3/biel_native33/matched_rows_30000.txt
say(){ echo "[posthoc25 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
until ! systemctl --user is-active --quiet biel-relations-rescore-AB; do sleep 60; done
cd $PM
run(){ # label run tokens rowsarg
  local label=$1 run=$2 tok=$3 rowsarg=$4
  for stage in patterns-groups bottleneck; do say "$label: $stage"; $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run --city biel --seed 20260930 --device cpu --population city $rowsarg --$stage --holdouts '' --accept-unbound --accept-code-change "directive 2026-10-01 items 2 and 5: post-hoc evaluation stages, evaluation code only" >> "$LOG" 2>&1 || say "$label: $stage rc!=0"; done
}
run "8x8 full set" $PMO/exp2_biel_U8E8_20260930 $PMO/tokens_scene_graph_cities_U8E8_20260929 ""
run "arm A 30000" $PMO/exp2_biel_armA_rows30000_20261001 $PMO/tokens_scene_graph_cities_U8E8_20260929 "--rows-file $ROWS"
run "arm B" $PMO/exp2_biel_cells11_region8_20260930 $PMO/tokens_native33_cells11_region8_20260930 "--rows-file $ROWS"
say "items 2 and 5 post-hoc stages done"
