#!/usr/bin/env bash
# Arm C (contract §5: the same 121 pooled cells as arm B, the NEW Biel atom dictionary; C - B isolates the dictionary) on card 0 beside
# arm D's main run (user go 13:19: arm C keeps card 0, never card 1). Replaces the arm-C stage of the resumed arms driver, whose arm-B
# re-entry the binding check refuses (its run was written before bindings). Chain: tokens (cpu) -> main + hold-outs (card 0; the
# hold-outs at the four conditions of item 3) -> post-hoc stages (items 2, 3, 4, 5) -> freeze.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_arms.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TC=$PMO/tokens_native33_cells11_biel33_20260930; RUN=$PMO/exp2_biel_cells11_biel33_20260930; ROWS=$OUT/matched_rows_30000.txt
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
say(){ echo "[armC $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONWARNINGS=ignore
COMMON="--root $ROOTDIR --tokens $TC --out $RUN --city biel --seed 20260930 --epochs 25 --population city --rows-file $ROWS"
[ -f $OUT/dictionary/biel_native33_m32768_k64_s0_conv/COOLED ] || { say "dictionary not cooled"; exit 1; }
say "tokens: 121 pooled cells with the Biel dictionary (cpu)"
( cd $R && OMP_NUM_THREADS=8 $PY graph_pipeline/attention_lane/native33/tokens_cells.py --dict biel33 --device cpu --out $TC >> "$LOG" 2>&1 ) || { say "token build FAILED"; exit 1; }
say "experiment 2 on card ${ARMC_CARD:-0}: main + hold-outs (apple, google, mapillary_expansion x four conditions)"
( cd $PM && CUDA_VISIBLE_DEVICES=${ARMC_CARD:-0} OMP_NUM_THREADS=6 /usr/bin/time -f "armC peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 $COMMON --device cuda --holdouts apple,google,mapillary_expansion --holdout-conditions full,content_nuisance,geometry_only,nuisance_only >> "$LOG" 2>&1 ); rc=$?; say "experiment 2 rc=$rc"; [ $rc = 0 ] || exit 2
for stage in patterns-groups bottleneck provider-signal relations-only; do
  say "post-hoc: $stage (cpu)"; ( cd $PM && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY -u -m eval2.run_experiment2 $COMMON --device cpu --holdouts '' --$stage >> "$LOG" 2>&1 ) || say "post-hoc $stage rc!=0"
done
say "freeze"; ( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.baseline_freeze --run $RUN --tokens $TC --rows-file $ROWS >> "$LOG" 2>&1 ); say "freeze rc=$?"; say "ARM C CHAIN DONE"
