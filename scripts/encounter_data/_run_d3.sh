#!/usr/bin/bash
# d3 chain (Codex d2 review, delivery predictive-data-d2-review-20261026; recipe data_recipe_d3.json): guard-only repairs. The numerical stages are
# reused READ-ONLY through pinned compatibility receipts (d3/inventory, d3/camera, d3/qualify -> d2; d3/teacher -> d1a): the compat steps authenticate
# them and record the evidence under d3/compat/; only cohorts reruns (campaign evidence for every evaluation capture, separate inferential support).
# CPU only; no GPU, no downloads, no fits. Entered through scripts/one_off/_gated_run.sh.
set -u
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; REPO=/home/jubooz/landscape_signatures; W=$REPO/v2_data/predictive_landscape_data_20261026
B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026; R=$W/data_recipe_d3.json; OUT=$B/d3; LOG=$W/logs/d3_chain.log
cd $REPO || exit 2
echo "$(date -Is) d3 chain start" >> $LOG
for name in inventory camera qualify teacher; do
  echo "$(date -Is) stage compat $name start" >> $LOG
  $P scripts/encounter_data/run_encounter_data.py --recipe $R --out $OUT compat --name $name >> $LOG 2>&1; rc=$?
  echo "$(date -Is) stage compat $name rc $rc" >> $LOG
  [ $rc -eq 0 ] || { echo "chain stopped at compat $name" >> $LOG; exit 3; }
done
echo "$(date -Is) stage cohorts start" >> $LOG
env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $R --out $OUT cohorts >> $LOG 2>&1; rc=$?
echo "$(date -Is) stage cohorts rc $rc" >> $LOG
[ $rc -eq 0 ] || { echo "chain stopped at cohorts" >> $LOG; exit 3; }
echo "$(date -Is) d3 chain complete" >> $LOG
