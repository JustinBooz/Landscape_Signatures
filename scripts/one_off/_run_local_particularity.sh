#!/usr/bin/env bash
# Goal 13 priority 3, local particularity (registration Addendum 9, 2026-10-02) on the corrected, converged full models: arm B now
# (card 0, a few minutes beside the pooled-code test), arm D once the pooled-code test has released card 0.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_goal13.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
say(){ echo "[lp $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lp(){ # arm tokens
  say "arm $1: local particularity"; ( cd $PM && $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $2 --out $PMO/s1b_biel_$1_20261002 --city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts "" --stop-rule v2 --patience 8 --min-delta 1e-3 --local-particularity --accept-code-change "Goal 13 priority 3 post-hoc stage (registration Addendum 9)" >> "$LOG" 2>&1 ); say "arm $1 rc=$?"
}
lp B $PMO/tokens_native33_cells11_region8_20260930
until ! systemctl --user is-active --quiet biel-pool; do sleep 60; done
lp D $OUT/tokens_native_biel33
say "LOCAL PARTICULARITY DONE"
