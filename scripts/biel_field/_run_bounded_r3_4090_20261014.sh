#!/usr/bin/env bash
# Biel field r3 recertification (Codex second review 2026-10-14, R2-1..R2-5): the bounded engineering chains through the ONE verified driver, serially, then the
# final-code benchmark, all into the r2 generation. Engineering cohorts only; no production fit, no selection.
R=/home/jubooz/landscape_signatures; OUT=$R/v2_data/biel_field_engineering_20261014_r3; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$OUT/logs/bounded_r3.log
say(){ echo "[r3 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
cd $R
for V in joint frozen_v3_heads geo_detached; do
  say "chain $V"; bash scripts/biel_field/_run_chain_4090_20261014.sh "$OUT" $V bounded_$V bounded; rc=$?; say "chain $V rc=$rc"; [ $rc = 0 ] || exit $rc
done
say "chain joint on territory fold 0 (development-fit entry on a bounded cohort)"; bash scripts/biel_field/_run_chain_4090_20261014.sh "$OUT" joint bounded_joint_territory0 bounded --territory-fold 0; rc=$?; say "chain territory0 rc=$rc"; [ $rc = 0 ] || exit $rc
say "chain joint on connected region 3 (NE quadrant held out)"; bash scripts/biel_field/_run_chain_4090_20261014.sh "$OUT" joint bounded_joint_region3 bounded --region-fold 3; rc=$?; say "chain region3 rc=$rc"; [ $rc = 0 ] || exit $rc
export CUDA_VISIBLE_DEVICES=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
say "benchmark"; bash scripts/one_off/_gated_run.sh 24 biel-field-benchmark-r3 $PY -u scripts/biel_field/biel_field.py benchmark --out "$OUT" --device cuda --workers 6 --depth 8 --batches 60 >> "$LOG" 2>&1; say "benchmark rc=$?"
say "R3 BOUNDED DONE"
