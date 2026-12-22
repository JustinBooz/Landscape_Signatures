#!/usr/bin/env bash
# Arm D post-main stages (15:26). The running chain `_run_armD.sh` would run its post-hoc stages without accepting the recorded
# evaluation-tool code change (arm_contrast.py, 14:20) and be refused; this driver waits for the main run's success marker, stops
# that chain's shell (its main process has exited by then), and runs: post-hoc stages (items 2, 3, 4, 5) -> freeze -> common
# targets + contrast over A, B, C, D once arm C has a summary.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_armD.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TOK=$OUT/tokens_native_biel33; RUN=$PMO/exp2_biel_native33_biel33_20261001; ROWS=$OUT/matched_rows_30000.txt
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; C=$PMO/exp2_biel_cells11_biel33_20260930
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930
say(){ echo "[armD-post $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
ACCEPT="--accept-code-change arm_contrast.py_identical-record_fix_14:20_evaluation-only_tool"
COMMON="--root $ROOTDIR --tokens $TOK --out $RUN --city biel --seed 20260930 --epochs 25 --population city --rows-file $ROWS $ACCEPT"
until [ -f $RUN/MAIN_RC ]; do sleep 300; done
[ "$(cat $RUN/MAIN_RC)" = 0 ] || { say "main rc=$(cat $RUN/MAIN_RC); post-main stages not run"; exit 2; }
say "main run complete; stopping the original chain shell and running the post-hoc stages"; systemctl --user stop biel-armD2 2>/dev/null; sleep 5
for stage in patterns-groups bottleneck provider-signal relations-only; do
  say "post-hoc: $stage (cpu)"; ( cd $PM && $PY -u -m eval2.run_experiment2 $COMMON --device cpu --holdouts '' --$stage >> "$LOG" 2>&1 ) || say "post-hoc $stage rc!=0"
done
say "freeze"; ( cd $PM && $PY -m eval2.baseline_freeze --run $RUN --tokens $TOK --rows-file $ROWS >> "$LOG" 2>&1 ); say "freeze rc=$?"
until [ -f $C/main/summary.json ]; do sleep 300; done; say "arm C summary present; common targets + contrast over A, B, C, D"
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 45 ]; do sleep 120; done
( cd $PM && $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_ABCD_common_targets_20261001.json --arm A=$A:$TA --arm B=$B:$TB --arm C=$C:$TC --arm D=$RUN:$TOK --device cpu >> "$LOG" 2>&1 ); say "common targets rc=$?"
( cd $PM && $PY -m eval2.arm_contrast --arm A=$A --arm B=$B --arm C=$C --arm D=$RUN --common $PMO/arm_contrast_ABCD_common_targets_20261001.json --out $R/v2/arm_contrast_ABCD_20261001 >> "$LOG" 2>&1 ); say "contrast rc=$?"
say "ARM D POST-MAIN DONE"
