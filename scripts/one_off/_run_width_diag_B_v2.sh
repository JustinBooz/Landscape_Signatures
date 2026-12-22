#!/usr/bin/env bash
# Width diagnostic on arm B (registration Addendum 7, 2026-10-02): width 128 with and without the residual content pathway; cards 0 and 1; each: training -> post-hoc stages; then common targets + contrast over B_S1b, B_S2b, B_W128, B_W128skip.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s2.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930
say(){ echo "[width $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=(--root $ROOTDIR --tokens $TB --city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts "" --stop-rule v2 --patience 8 --min-delta 1e-3 --d 128)
variant(){ # tag extra flags...
  local tag=$1; shift; local run=$PMO/${tag}_biel_B_20261002
  if [ ! -f $run/main/summary.json ]; then
    say "$tag arm B: training (--d 128 $*)"; ( cd $PM && $PY -u -m eval2.run_experiment2 "${BASE[@]}" --out $run "$@" --conditions full --refit-heads --skip-dictionaries >> "$LOG" 2>&1 ); local rc=$?; say "$tag arm B training rc=$rc"; [ $rc = 0 ] || return 1
  fi
  for st in relations-only stage-probes grad-audit patterns-groups; do
    say "$tag arm B: $st"; ( cd $PM && $PY -u -m eval2.run_experiment2 "${BASE[@]}" --out $run "$@" --$st --accept-code-change "width diagnostic post-hoc evaluation stages" >> "$LOG" 2>&1 ) || say "$tag arm B: $st rc!=0"
  done
}
# v2 (13:40): card 0 is free since S1b ended, so the plain width-128 run starts there now; the pathway run follows the S2 variants on card 1
( export CUDA_VISIBLE_DEVICES=0; variant w128 ) &
( until ! systemctl --user is-active --quiet biel-s2v; do sleep 60; done; export CUDA_VISIBLE_DEVICES=1; variant w128skip --arch content_skip ) &
wait
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 55 ]; do sleep 120; done
say "common targets + contrast over B_S1b, B_S2b, B_W128, B_W128skip"
( cd $PM && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_width_B_common_targets_20261002.json --arm B_S1b=$PMO/s1b_biel_B_20261002:$TB --arm B_S2b=$PMO/s2b_biel_B_20261002:$TB --arm B_W128=$PMO/w128_biel_B_20261002:$TB --arm B_W128skip=$PMO/w128skip_biel_B_20261002:$TB --device cpu >> "$LOG" 2>&1 ); say "common targets rc=$?"
( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.arm_contrast --arm B_S1b=$PMO/s1b_biel_B_20261002 --arm B_S2b=$PMO/s2b_biel_B_20261002 --arm B_W128=$PMO/w128_biel_B_20261002 --arm B_W128skip=$PMO/w128skip_biel_B_20261002 --common $PMO/arm_contrast_width_B_common_targets_20261002.json --out $R/v2/arm_contrast_width_B_20261002 >> "$LOG" 2>&1 ); say "contrast rc=$?"
say "WIDTH DIAGNOSTIC DONE"
