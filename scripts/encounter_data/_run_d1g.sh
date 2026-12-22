#!/usr/bin/bash
# d1g chain (Codex d1-repair-20261026T0803Z): metadata-first inventory with the positive payload gate -> bound camera features (resume bound to input /
# producer / runtime / output identities) -> repeat-pair qualification -> protected cohorts + accepted preflight. New output root d1g; d1g/teacher is a
# link to the completed, independently admitted extraction in d1a/teacher. CPU only (no GPU, no downloads, no fits).
set -u
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; REPO=/home/jubooz/landscape_signatures; W=$REPO/v2_data/predictive_landscape_data_20261026
B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026; R=$W/data_recipe_d1g.json; OUT=$B/d1g; LOG=$W/logs/d1g_chain.log
cd $REPO || exit 2
echo "$(date -Is) d1g chain start" > $LOG
for st in inventory camera qualify cohorts; do
  echo "$(date -Is) stage $st start" >> $LOG
  env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $R --out $OUT $st --workers 4 >> $LOG 2>&1; rc=$?
  echo "$(date -Is) stage $st rc $rc" >> $LOG
  [ $rc -eq 0 ] || { echo "chain stopped at $st" >> $LOG; exit 3; }
done
echo "$(date -Is) d1g chain complete" >> $LOG
