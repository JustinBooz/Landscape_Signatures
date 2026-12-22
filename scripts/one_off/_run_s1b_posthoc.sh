#!/usr/bin/env bash
# S1 post-hoc (registration Addendum 4): on each corrected, converged full model: relation records with identities, corrected
# recurrence (v2), stage-wise content / transition probes, per-objective gradient shares, provider read-outs (pattern profile and
# scene code; the scene-code read-out also on arm B's full_noprovider), information-loss probes; then common targets and the
# contrast over the existing generation and S1 together (every ordered pair: same-arm S1 - 25-epoch, B - A, C - B, D - C, D - B).
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s1b.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; C=$PMO/exp2_biel_cells11_biel33_20260930; D=$PMO/exp2_biel_native33_biel33_20261001
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[s1b-post $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
post(){ # arm tokens card   (waits for that arm's training marker; runs every stage on its card)
  local name=$1 tok=$2 card=$3 run=$PMO/s1b_biel_${1}_20261002
  until [ -f $run/S1_RC ]; do sleep 120; done; [ "$(cat $run/S1_RC)" = 0 ] || { say "arm $name: training rc $(cat $run/S1_RC); post-hoc skipped"; return 1; }
  for st in relations-only patterns-groups stage-probes grad-audit provider-signal provider-code bottleneck; do
    say "arm $name: $st (card $card)"; ( cd $PM && CUDA_VISIBLE_DEVICES=$card $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run --city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts '' --stop-rule v2 --patience 8 --min-delta 1e-3 --$st --accept-code-change "S1 post-hoc evaluation stages (registration Addendum 4); training code unchanged since the run" >> "$LOG" 2>&1 ) || say "arm $name: $st rc!=0"
  done
}
( post D $TD 0 ) &
( post B $TB 1; post C $TC 1; post A $TA 1 ) &
wait
until ! systemctl --user is-active --quiet biel-review-diag1; do sleep 120; done
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 55 ]; do sleep 120; done
say "common targets over both generations (cpu)"
S=$PMO/s1b_biel
( cd $PM && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_S1b_common_targets_20261002.json --arm A25=$A:$TA --arm B25=$B:$TB --arm C25=$C:$TC --arm D25=$D:$TD --arm A=${S}_A_20261002:$TA --arm B=${S}_B_20261002:$TB --arm C=${S}_C_20261002:$TC --arm D=${S}_D_20261002:$TD --device cpu >> "$LOG" 2>&1 ); say "common targets rc=$?"
( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.arm_contrast --arm A25=$A --arm B25=$B --arm C25=$C --arm D25=$D --arm A=${S}_A_20261002 --arm B=${S}_B_20261002 --arm C=${S}_C_20261002 --arm D=${S}_D_20261002 --common $PMO/arm_contrast_S1b_common_targets_20261002.json --out $R/v2/arm_contrast_S1b_20261002 >> "$LOG" 2>&1 ); say "contrast rc=$?"
say "S1 POST-HOC DONE"
