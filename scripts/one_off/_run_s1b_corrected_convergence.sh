#!/usr/bin/env bash
# S1b (registration Addendum 4a, 2026-10-02): corrected content supervision (F50) + convergence under stop rule v2 (F51: validation
# under fixed masks, lowest-loss checkpoint, patience 8, min improvement 1e-3), cap 200 epochs, same partition and seed; full condition
# (+ full_noprovider on arm B); dictionaries stage skipped; refits and the pattern layer kept. Arm D on card 0; B, C, A on card 1.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s1b.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[s1b $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
arm(){ # name tokens card conditions
  local name=$1 tok=$2 card=$3 conds=$4 run=$PMO/s1b_biel_${1}_20261002
  [ -f $run/main/summary.json ] && { say "arm $name: summary present"; return 0; }
  say "arm $name on card $card: conditions $conds, cap 200 epochs"
  ( cd $PM && CUDA_VISIBLE_DEVICES=$card /usr/bin/time -f "s1 arm $name peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $run --city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts '' --conditions $conds --refit-heads --skip-dictionaries --stop-rule v2 --patience 8 --min-delta 1e-3 >> "$LOG" 2>&1 ); local rc=$?; echo $rc > $run/S1_RC; say "arm $name rc=$rc"
}
( arm D $TD 0 full ) &
( arm B $TB 1 full,full_noprovider; arm C $TC 1 full; arm A $TA 1 full ) &
wait; say "S1 TRAINING DONE"
