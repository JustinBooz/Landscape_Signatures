#!/usr/bin/bash
# d1f camera stage only (the inventory receipt was re-bound by _run_d1f_camera.sh; the d1e camera outputs were preserved in camera_d1e_superseded/ and removed from the live folder as the explicit repair).
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; REPO=/home/jubooz/landscape_signatures; W=$REPO/v2_data/predictive_landscape_data_20261026; B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026; LOGC=$W/logs/d1f_camera.log
cd $REPO || exit 2; echo "$(date -Is) camera d1f start" > $LOGC
env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $W/data_recipe_d1f.json --out $B/d1a camera --workers 4 >> $LOGC 2>&1; rc=$?; echo "camera rc $rc" >> $LOGC; exit $rc
