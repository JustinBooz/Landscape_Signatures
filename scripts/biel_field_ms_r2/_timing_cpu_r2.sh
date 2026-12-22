#!/usr/bin/env bash
# Timing of the FULL evaluation (engineering; capped fits): capture_fold:0 evaluated on CPU twice, in folders that hard-link the final bounded
# atoms and fits: (1) the same 8,000-row cohort as the GPU bounded evaluation (per-part GPU / CPU ratios on identical work), (2) all scored
# rows. The forecast scales the full-row CPU part times by those ratios. Niced, 4 threads, beside the live campaign.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; G=$R/v2_data/biel_field_multiscale_20261018_r2; B=$G/bounded; REC=$B/recipe_bounded.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore; cd $R
for name in timing_cpu_fullrow; do   # (the 8,000-row CPU timing ran at 21:23: 1,955 s, log in logs/superseded/timing_cpu_oom_2205.log)
  F=$G/$name; mkdir -p $F/runs/capture_fold_0 $F/inputs; [ -d $F/runs/capture_fold_0/atoms ] || cp -al $B/runs/capture_fold_0/atoms $B/runs/capture_fold_0/fits $F/runs/capture_fold_0/
  cp -p $B/runs/capture_fold_0/protocol.json $F/runs/capture_fold_0/; cp -p $B/inputs/* $F/inputs/
  rows=""; [ $name = timing_cpu_8000 ] && rows="--rows 8000"
  echo "== [cpu] evaluate capture_fold:0 $rows -> $name $(date '+%T')"; /usr/bin/time -f "   wall %e s, max rss %M kB" $PY -u scripts/biel_field_ms_r2/biel_field_ms_r2.py evaluate --protocol capture_fold:0 $rows --recipe $REC --out $F --device cpu; echo "   rc=$?"
done
echo "== done $(date '+%T')"
