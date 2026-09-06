#!/usr/bin/env bash
# DINO.txt atom pass: battery (code path + null + characterisation) then run. Gate >= 40 G (7B codes CSR->CSC).
set -u; cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; L=../v2_data/logs/s42_atom_pass.log
export LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 OMP_NUM_THREADS=12 CUDA_VISIBLE_DEVICES=
echo "[s42-run $(date '+%m-%d %H:%M:%S')] === battery ===" >> "$L"
nice -n 10 "$PY" s42_dinotxt_atom_pass.py battery >> "$L" 2>&1 || { echo "[s42-run] battery FAIL — no run" >> "$L"; exit 2; }
echo "[s42-run $(date '+%m-%d %H:%M:%S')] === run ===" >> "$L"
nice -n 10 "$PY" s42_dinotxt_atom_pass.py run >> "$L" 2>&1; rc=$?; echo "[s42-run $(date '+%m-%d %H:%M:%S')] run rc=$rc" >> "$L"; exit $rc
