#!/usr/bin/env bash
# Arm D (contract §5: 1,089 native ViT-L tokens, the new Biel atom dictionary, the same 30,000 matched rows, the same global-attention
# encoder), user "go" 2026-10-01 13:19: main run on the 5090 (card 0), the three provider hold-outs at four conditions on the 4090
# (card 1) once the dictionary has cooled and arm B's hold-outs have ended. Self-sequencing: dataset -> main || hold-outs ->
# post-hoc evaluation stages (items 2, 3, 4, 5) -> common targets + contrast over A, B, C, D once arm C has a summary.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_armD.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
DICT=$OUT/dictionary/biel_native33_m32768_k64_s0_conv; TOK=$OUT/tokens_native_biel33; RUN=$PMO/exp2_biel_native33_biel33_20261001; ROWS=$OUT/matched_rows_30000.txt
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; C=$PMO/exp2_biel_cells11_biel33_20260930
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930
say(){ echo "[armD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
COMMON="--root $ROOTDIR --tokens $TOK --out $RUN --city biel --seed 20260930 --epochs 25 --population city --rows-file $ROWS"
until [ -f $DICT/COOLED ]; do sleep 120; done; say "dictionary cooled (epoch $(cat $DICT/COOLED))"
if [ ! -f $TOK/memmap_manifest.json ]; then
  say "dataset: 1,089 native tokens x 30,000 rows with the Biel dictionary (card 0)"
  ( cd $R && CUDA_VISIBLE_DEVICES=0 $PY graph_pipeline/attention_lane/native33/tokens_native.py --dict biel33 --out $TOK --device cuda >> "$LOG" 2>&1 ) || { say "dataset FAILED"; exit 1; }
fi
say "dataset rows: $($PY -c "import json; print(json.load(open('$TOK/memmap_manifest.json'))['rows'])") ($(du -sh $TOK | cut -f1))"
mkdir -p $RUN
if [ ! -f $RUN/main/summary.json ]; then
  say "main run on card 0 (9 conditions, 25 epochs)"
  ( cd $PM && CUDA_VISIBLE_DEVICES=0 /usr/bin/time -f "armD main peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 $COMMON --device cuda --holdouts '' >> "$LOG" 2>&1; echo $? > $RUN/MAIN_RC; say "main rc=$(cat $RUN/MAIN_RC)" ) &
else echo 0 > $RUN/MAIN_RC; fi
until [ -f $RUN/binding.json ]; do sleep 60; done
until ! systemctl --user is-active --quiet biel-exp2-armB4; do sleep 120; done
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 30 ]; do sleep 120; done
say "hold-outs on card 1 (apple, google, mapillary_expansion x full, content_nuisance, geometry_only, nuisance_only), avail $(free -g | awk 'NR==2{print $7}') GB"
( cd $PM && CUDA_VISIBLE_DEVICES=1 /usr/bin/time -f "armD hold-outs peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 $COMMON --device cuda --skip-main --holdouts apple,google,mapillary_expansion --holdout-conditions full,content_nuisance,geometry_only,nuisance_only >> "$LOG" 2>&1; echo $? > $RUN/HOLDOUTS_RC; say "hold-outs rc=$(cat $RUN/HOLDOUTS_RC)" ) &
wait
[ "$(cat $RUN/MAIN_RC)" = 0 ] || { say "main run failed; chain stopped"; exit 2; }
for stage in patterns-groups bottleneck provider-signal relations-only; do
  say "post-hoc: $stage (cpu)"; ( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -u -m eval2.run_experiment2 $COMMON --device cpu --holdouts '' --$stage >> "$LOG" 2>&1 ) || say "post-hoc $stage rc!=0"
done
say "freeze"; ( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.baseline_freeze --run $RUN --tokens $TOK --rows-file $ROWS >> "$LOG" 2>&1 ); say "freeze rc=$?"
until [ -f $C/main/summary.json ]; do sleep 300; done; say "arm C summary present; common targets + contrast over A, B, C, D"
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 40 ]; do sleep 120; done
( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_ABCD_common_targets_20261001.json --arm A=$A:$TA --arm B=$B:$TB --arm C=$C:$TC --arm D=$RUN:$TOK --device cpu >> "$LOG" 2>&1 ); say "common targets rc=$?"
( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.arm_contrast --arm A=$A --arm B=$B --arm C=$C --arm D=$RUN --common $PMO/arm_contrast_ABCD_common_targets_20261001.json --out $R/v2/arm_contrast_ABCD_20261001 >> "$LOG" 2>&1 ); say "contrast rc=$?"
say "ARM D CHAIN DONE"
