#!/usr/bin/env bash
# Review 2026-10-02 diagnostics on the EXISTING (uncorrected-supervision) generation, CPU, one stage at a time:
# arm C's missing post-hoc stages; the corrected recurrence stage (v2) and the stage-wise content / transition probes on A, B, C, D;
# then common targets and the contrast over every ordered arm pair (direct C - B, D - C).
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_review_diag.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; C=$PMO/exp2_biel_cells11_biel33_20260930; D=$PMO/exp2_biel_native33_biel33_20261001
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[diag1 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore
stage(){ # arm run tokens stage
  say "arm $1: $4"; ( cd $PM && $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $3 --out $2 --city biel --seed 20260930 --epochs 25 --device cpu --population city --rows-file $ROWS --holdouts '' --$4 --accept-unbound --accept-code-change "review 2026-10-02 diagnostics (evaluation stages; the run's trained models are untouched)" >> "$LOG" 2>&1 ) || say "arm $1: $4 rc!=0"
}
for st in bottleneck provider-signal relations-only; do stage C $C $TC $st; done
for spec in "A|$A|$TA" "B|$B|$TB" "C|$C|$TC" "D|$D|$TD"; do IFS='|' read -r nm run tok <<< "$spec"; stage $nm $run $tok patterns-groups; stage $nm $run $tok stage-probes; done
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 50 ]; do sleep 120; done
say "common targets, every ordered pair"; ( cd $PM && $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_ABCD_common_targets_20261001.json --arm A=$A:$TA --arm B=$B:$TB --arm C=$C:$TC --arm D=$D:$TD --device cpu >> "$LOG" 2>&1 ); say "common targets rc=$?"
( cd $PM && $PY -m eval2.arm_contrast --arm A=$A --arm B=$B --arm C=$C --arm D=$D --common $PMO/arm_contrast_ABCD_common_targets_20261001.json --out $R/v2/arm_contrast_ABCD_20261001 >> "$LOG" 2>&1 ); say "contrast rc=$?"
say "GEN-1 DIAGNOSTICS DONE"
