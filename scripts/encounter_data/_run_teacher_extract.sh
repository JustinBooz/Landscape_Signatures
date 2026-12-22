#!/usr/bin/bash
# Resumable driver of the later-Apple frozen-teacher extraction (handoff section 3), meant to run as a user unit:
#   systemctl --user reset-failed encounter-teacher-extract 2>/dev/null; systemd-run --user --unit=encounter-teacher-extract -p ManagedOOMPreference=avoid \
#     /usr/bin/bash /home/jubooz/landscape_signatures/scripts/encounter_data/_run_teacher_extract.sh
# measure (64 images, forecast) then extract in gated chunks (teacher_driver through _gated_run.sh, card lock per chunk, released between chunks);
# every invocation is resumable: completed batches are re-verified, nothing is recomputed. Stop file: v2_data/predictive_landscape_data_20261026/STOP_EXTRACT
set -u
R=/home/jubooz/landscape_signatures; W=$R/v2_data/predictive_landscape_data_20261026; B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026/d1a
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; RECIPE=$W/data_recipe_d1a.json; LOG=$W/logs/teacher_extract.log
say() { echo "[extract $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
cd "$R" || exit 64
say "start (pid $$)"
export OMP_NUM_THREADS=4
if [ -f "$W/STOP_EXTRACT" ]; then say "stop file present; not starting"; exit 0; fi
$PY scripts/encounter_data/run_encounter_data.py --recipe "$RECIPE" --out "$B" teacher --mode measure >> "$LOG" 2>&1; rc=$?; say "measure rc $rc"
[ $rc -eq 0 ] || exit $rc
for attempt in 1 2 3 4 5 6; do
  if [ -f "$W/STOP_EXTRACT" ]; then say "stop file present; leaving the store resumable"; exit 0; fi
  $PY scripts/encounter_data/run_encounter_data.py --recipe "$RECIPE" --out "$B" teacher --mode extract >> "$LOG" 2>&1; rc=$?; say "extract attempt $attempt rc $rc"
  [ $rc -eq 0 ] && break
  sleep 300
done
say "end rc $rc"; exit $rc
