#!/usr/bin/env bash
# Arm D (existing generation) stage probes, rerun after the float16-activation fix in stage_probes.py (11:25); waits for the diag1 unit.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_review_diag.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
until ! systemctl --user is-active --quiet biel-review-diag1; do sleep 60; done
echo "[diag1 $(date '+%m-%d %H:%M:%S')] arm D: stage-probes (rerun)" | tee -a "$LOG"
cd $PM && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore $PY -u -m eval2.run_experiment2 --root $R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929 --tokens $OUT/tokens_native_biel33 --out $PMO/exp2_biel_native33_biel33_20261001 --city biel --seed 20260930 --epochs 25 --device cpu --population city --rows-file $OUT/matched_rows_30000.txt --holdouts '' --stage-probes --accept-code-change "review 2026-10-02 diagnostics (evaluation stages)" >> "$LOG" 2>&1; echo "[diag1 $(date '+%m-%d %H:%M:%S')] arm D: stage-probes rerun rc=$?" | tee -a "$LOG"
