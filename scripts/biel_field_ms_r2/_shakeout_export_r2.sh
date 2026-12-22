#!/usr/bin/env bash
# Query-route shakeout (engineering): export the capture_fold:0 bounded fits and run the deterministic examples on CPU.
set -eu
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018_r2/bounded; REC=$B/recipe_bounded.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore; cd $R
/usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py export --protocol capture_fold:0 --variant multires --export-name shakeout_capture_fold_0 --recipe $REC --out $B
/usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py examples --export-name shakeout_capture_fold_0 --recipe $REC --out $B
