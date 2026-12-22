#!/usr/bin/env bash
# Bounded CPU checks of the repair generation r2 (engineering; not a substantive run): inputs (sidecar schema 3), ladder (registered
# bounded 2,000 queries / 300 nodes), atoms for capture_fold:0 and campaign_fold:0. Niced, 4 threads, beside the live campaign.
set -eu
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018_r2/bounded; REC=$B/recipe_bounded.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore
cd $R
for st in inputs ladder; do echo "== $st $(date '+%T')"; $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py $st --recipe $REC --out $B --device cpu; done
for p in capture_fold:0 campaign_fold:0; do echo "== atoms $p $(date '+%T')"; $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py atoms --protocol $p --recipe $REC --out $B --device cpu; done
echo "== done $(date '+%T')"
