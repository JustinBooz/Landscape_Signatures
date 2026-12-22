#!/usr/bin/env bash
# S2 (registration Addendum 5, 2026-10-02): retained-content supervision on visible cells (--loss-opts retain_content), full condition,
# stop rule v2, same partition and seed. Arm B on card 1 once S1b's arm A training has ended; arm D on card 0 after its S1b post-hoc,
# only if its S1b read-outs meet the registered precondition. Each arm: training -> post-hoc stages -> contrast against its S1b model.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s2.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[s2 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FLAGS=(--city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts "" --stop-rule v2 --patience 8 --min-delta 1e-3 --loss-opts retain_content,retain_cells=2048)   # an array: the empty --holdouts argument must survive
arm(){ # name tokens card
  local name=$1 tok=$2 card=$3 run=$PMO/s2_biel_${1}_20261002 base=$PMO/s1b_biel_${1}_20261002
  if [ ! -f $run/main/summary.json ]; then
    say "arm $name on card $card: full condition with retained-content supervision"
    ( cd $PM && CUDA_VISIBLE_DEVICES=$card /usr/bin/time -f "s2 arm $name peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run "${FLAGS[@]}" --conditions full --refit-heads --skip-dictionaries >> "$LOG" 2>&1 ); local rc=$?; say "arm $name training rc=$rc"; [ $rc = 0 ] || return 1
  fi
  for st in relations-only stage-probes grad-audit provider-code patterns-groups; do
    say "arm $name: $st"; ( cd $PM && CUDA_VISIBLE_DEVICES=$card $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run "${FLAGS[@]}" --$st --accept-code-change "S2 post-hoc evaluation stages" >> "$LOG" 2>&1 ) || say "arm $name: $st rc!=0"
  done
  until [ -f $base/main/patterns_groups_v2.json ] && [ "$(free -g | awk 'NR==2{print $7}')" -ge 55 ]; do sleep 120; done
  say "arm $name: common targets + contrast against S1b"
  ( cd $PM && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_S2_${name}_common_targets_20261002.json --arm ${name}_S1b=$base:$tok --arm ${name}_S2=$run:$tok --device cpu >> "$LOG" 2>&1 ); say "arm $name common targets rc=$?"
  ( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.arm_contrast --arm ${name}_S1b=$base --arm ${name}_S2=$run --common $PMO/arm_contrast_S2_${name}_common_targets_20261002.json --out $R/v2/arm_contrast_S2_${name}_20261002 >> "$LOG" 2>&1 ); say "arm $name contrast rc=$?"
}
( until [ -f $PMO/s1b_biel_A_20261002/S1_RC ]; do sleep 60; done; arm B $TB 1 ) &
( D1=$PMO/s1b_biel_D_20261002/main
  until [ -f $D1/bottleneck.json ] || { [ -f $PMO/s1b_biel_D_20261002/S1_RC ] && [ "$(cat $PMO/s1b_biel_D_20261002/S1_RC)" != 0 ]; }; do sleep 300; done
  ok=$($PY -c "
import json
try:
    s = json.load(open('$D1/stage_probes.json'))['content_top_atom']; g = json.load(open('$D1/grad_audit.json'))['selected_checkpoint']['share_of_summed_norms']
    drop = s['content_projection']['logistic']['balanced_accuracy'] - s['post_transformer']['logistic']['balanced_accuracy']; share = sum(v for k, v in g.items() if k.startswith('content_'))
    print('yes' if drop >= 0.10 and share < 0.15 else 'no', round(drop, 3), round(share, 3))
except Exception as e: print('no', repr(e)[:80])")
  say "arm D precondition (drop >= 0.10, content share < 0.15): $ok"
  case "$ok" in yes*) arm D $TD 0;; *) say "arm D: S2 not run (precondition not met or read-outs missing)";; esac ) &
wait; say "S2 DONE"
