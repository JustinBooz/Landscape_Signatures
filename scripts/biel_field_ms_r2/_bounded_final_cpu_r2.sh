#!/usr/bin/env bash
# Final bounded checks of the repair generation r2 on CPU, ONE code identity throughout (engineering; capped 2-epoch fits are checks, not
# converged fits): inputs, ladder (bounded), atoms + five capped fits + an 8,000-row evaluation for capture_fold:0 and campaign_fold:0, export and
# examples, then the ladder at the REGISTERED size in a timing folder. Niced, 4 threads, beside the live campaign; no card is used.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; G=$R/v2_data/biel_field_multiscale_20261018_r2; B=$G/bounded_final; REC=$B/recipe_bounded.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore; cd $R
cpu(){ echo "== [cpu] $* $(date '+%T')"; /usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py "$@" --device cpu; echo "   rc=$?"; }
cpu inputs --recipe $REC --out $B; cpu ladder --recipe $REC --out $B
for p in capture_fold:0 campaign_fold:0; do
  cpu atoms --protocol $p --recipe $REC --out $B
  for v in blind multires neighbour neighbour_reassigned neighbour_nbr; do cpu fit --protocol $p --variant $v --epochs 2 --recipe $REC --out $B; done
  cpu evaluate --protocol $p --rows 8000 --recipe $REC --out $B
done
cpu export --protocol capture_fold:0 --variant multires --export-name capture_fold_0__multires --recipe $REC --out $B; cpu examples --export-name capture_fold_0__multires --recipe $REC --out $B
T=$G/timing_ladder; mkdir -p $T/inputs; cp -p $B/inputs/* $T/inputs/; cpu ladder --recipe $R/config/biel_field_ms_recipe_20261018_r2.json --out $T
echo "== all done $(date '+%T')"
