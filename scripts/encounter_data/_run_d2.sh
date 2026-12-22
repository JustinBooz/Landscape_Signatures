#!/usr/bin/bash
# d2 chain (Codex d1 final review, delivery predictive-data-d1-final-review-20261026; recipe data_recipe_d2.json): inventory (inherited-role closure,
# decode identities adopted from the receipt-bound d1g inventory, no payload re-read) -> camera (binding-v2 features of the same admitted population,
# effective-support matcher, matcher audit) -> teacher compatibility receipt (d2/teacher is a link to the completed d1a store, read-only) ->
# qualify (effective-support requalification of the fixed candidates) -> cohorts (campaign gate, provenance cache, consumability). CPU only; no GPU,
# no downloads, no fits. Entered through scripts/one_off/_gated_run.sh.
set -u
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; REPO=/home/jubooz/landscape_signatures; W=$REPO/v2_data/predictive_landscape_data_20261026
B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026; R=$W/data_recipe_d2.json; OUT=$B/d2; LOG=$W/logs/d2_chain.log
cd $REPO || exit 2
echo "$(date -Is) d2 chain start" >> $LOG
for st in inventory camera compat qualify cohorts; do
  echo "$(date -Is) stage $st start" >> $LOG
  env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $R --out $OUT $st --workers 4 --name teacher >> $LOG 2>&1; rc=$?
  echo "$(date -Is) stage $st rc $rc" >> $LOG
  [ $rc -eq 0 ] || { echo "chain stopped at $st" >> $LOG; exit 3; }
done
echo "$(date -Is) d2 chain complete" >> $LOG
