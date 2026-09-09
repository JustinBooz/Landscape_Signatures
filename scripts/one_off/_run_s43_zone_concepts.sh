#!/usr/bin/env bash
# zone concept profiles (s43): battery then run. CPU. Gate >= 24 G.
set -u; cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; L=../v2_data/logs/s43_zone_concepts.log
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
echo "[s43-run $(date '+%m-%d %H:%M:%S')] === battery ===" >> "$L"
nice -n 10 "$PY" s43_zone_concept_profiles.py battery >> "$L" 2>&1 || { echo "[s43-run] battery FAIL — no run" >> "$L"; exit 2; }
echo "[s43-run $(date '+%m-%d %H:%M:%S')] === run ===" >> "$L"
nice -n 10 "$PY" s43_zone_concept_profiles.py run >> "$L" 2>&1; rc=$?; echo "[s43-run $(date '+%m-%d %H:%M:%S')] run rc=$rc" >> "$L"; exit $rc
