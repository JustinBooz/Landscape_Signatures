#!/usr/bin/env bash
# Arms B and C of the matched comparison (Goal 12; contract §5): 11 x 11-cell token datasets from the native store with the
# existing region dictionary (B) and the new Biel dictionary (C), then the corrected evaluation generation on each with the
# SAME rows and partition seed as arm A (exp2_biel_U8E8_20260930). Waits on the producing stages' markers.
set -uo pipefail
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; OUT=/media/jubooz/DISK_3/biel_native33; PM=$R/graph_pipeline/attention_lane/place_model
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model; LOG=$R/v2_data/logs/biel_native33_arms.log
say(){ echo "[native33-arms $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
arm(){ # name dict tokens_dir out_dir
  local name=$1 dict=$2 tok=$3 out=$4
  say "arm $name: tokens ($dict)"; OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore $PY $R/graph_pipeline/attention_lane/native33/tokens_cells.py --dict $dict --device cpu --out $tok >> "$LOG" 2>&1 || { say "arm $name: token build failed"; return 1; }
  say "arm $name: experiment 2 on card 0 (same seed, same rows)"
  until ! systemctl --user is-active --quiet place-exp2-biel5; do sleep 120; done      # the 8 x 8 run (arm A) owns card 0 until its hold-outs end
  ( cd $PM && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $tok --out $out --city biel --seed 20260930 --epochs 25 --device cuda --population city --refit-heads --rows-file $OUT/matched_rows_30000.txt >> "$LOG" 2>&1 ) || { say "arm $name: experiment 2 rc!=0"; return 1; }
  say "arm $name: complete -> $out"
}
until [ -f $OUT/EXTRACTION_COMPLETE ]; do sleep 120; done; say "native extraction complete"
# arm A on exactly the comparison rows (8 x 8 tokens, same seed): the reference every other arm is paired against
say "arm A: experiment 2 on the 30,000 identity-verified rows"; until ! systemctl --user is-active --quiet place-exp2-biel5; do sleep 120; done
( cd $PM && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $PMO/tokens_scene_graph_cities_U8E8_20260929 --out $PMO/exp2_biel_armA_rows30000_20261001 --city biel --seed 20260930 --epochs 25 --device cuda --population city --refit-heads --rows-file $OUT/matched_rows_30000.txt --holdouts apple,google >> "$LOG" 2>&1 ) || say "arm A: experiment 2 rc!=0"
say "arm A: complete" 
arm B region8 $PMO/tokens_native33_cells11_region8_20260930 $PMO/exp2_biel_cells11_region8_20260930 || exit 1
until [ -f $OUT/dictionary/biel_native33_m32768_k64_s0_conv/COOLED ]; do sleep 300; done; say "Biel dictionary cooled"
arm C biel33 $PMO/tokens_native33_cells11_biel33_20260930 $PMO/exp2_biel_cells11_biel33_20260930 || exit 1
say "arms B and C complete"
