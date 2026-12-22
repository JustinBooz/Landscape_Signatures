#!/usr/bin/env bash
# Arm D main run on card 0, relaunched after the 16:23 CUDA out-of-memory at the start of its fourth condition (4.07 GiB requested with
# 8.77 GiB reserved but unallocated: allocator fragmentation across conditions, the same failure the hold-outs met at 15:21) with
# expandable segments. Resumes: the three finished conditions keep their results. Writes MAIN_RC on exit; `_run_armD_postmain.sh`
# continues from a 0.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_armD.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
TOK=$OUT/tokens_native_biel33; RUN=$PMO/exp2_biel_native33_biel33_20261001; ROWS=$OUT/matched_rows_30000.txt
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
say(){ echo "[armD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--root $ROOTDIR --tokens $TOK --out $RUN --city biel --seed 20260930 --epochs 25 --population city --rows-file $ROWS"
rm -f $RUN/MAIN_RC
say "main run relaunched on card 0 with expandable segments (resuming three finished conditions)"
cd $PM && /usr/bin/time -f "armD main peak RSS %M KB, %e s" -a -o "$LOG" $PY -u -m eval2.run_experiment2 $COMMON --device cuda --holdouts '' --accept-code-change "arm_contrast.py identical-record fix 14:20: an evaluation-only tool outside the training path; the run's own code is unchanged" >> "$LOG" 2>&1; rc=$?; echo $rc > $RUN/MAIN_RC; say "main rc=$rc"
