#!/usr/bin/env bash
# S1 (registration Addendum 4, 2026-10-02): corrected content supervision (F50) + convergence. The full condition only, existing
# validation rule (patience 4, min improvement 1e-4), epoch cap 200, same partition and seed; the slow dictionaries stage skipped;
# matched-exposure refits and the pattern layer kept. Arm D on card 0; arms B (+ full_noprovider), C, A in sequence on card 1.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s1.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[s1 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
arm(){ # name tokens card conditions
  local name=$1 tok=$2 card=$3 conds=$4 run=$PMO/s1_biel_${1}_20261002
  [ -f $run/main/summary.json ] && { say "arm $name: summary present"; return 0; }
  say "arm $name on card $card: conditions $conds, cap 200 epochs"
  ( cd $PM && CUDA_VISIBLE_DEVICES=$card /usr/bin/time -f "s1 arm $name peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run --city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts '' --conditions $conds --refit-heads --skip-dictionaries >> "$LOG" 2>&1 ); local rc=$?; echo $rc > $run/S1_RC; say "arm $name rc=$rc"
}
( arm D $TD 0 full ) &
( arm B $TB 1 full,full_noprovider; arm C $TC 1 full; arm A $TA 1 full ) &
wait; say "S1 TRAINING DONE"
