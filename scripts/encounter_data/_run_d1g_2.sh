#!/usr/bin/bash
# d1g chain, second launch after the holdout-closure repair (exposure_d1g-holdout-expansion-20261026T1135Z.json): the d1g inventory is complete (rc 0);
# this runs camera -> qualify -> cohorts under recipe d1g. CPU only.
set -u
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; REPO=/home/jubooz/landscape_signatures; W=$REPO/v2_data/predictive_landscape_data_20261026
B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026; R=$W/data_recipe_d1g.json; OUT=$B/d1g; LOG=$W/logs/d1g_chain_2.log
cd $REPO || exit 2
echo "$(date -Is) d1g chain (2) start" > $LOG
for st in camera qualify cohorts; do
  echo "$(date -Is) stage $st start" >> $LOG
  env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $R --out $OUT $st --workers 4 >> $LOG 2>&1; rc=$?
  echo "$(date -Is) stage $st rc $rc" >> $LOG
  [ $rc -eq 0 ] || { echo "chain stopped at $st" >> $LOG; exit 3; }
done
echo "$(date -Is) d1g chain complete" >> $LOG
