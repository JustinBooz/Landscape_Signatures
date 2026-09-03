#!/usr/bin/bash
# B6 detection-floor recalibration (GEOMETRY_TEST_PROGRAMME open item; the
# register calls it "the largest genuine gap"): unequal-mass / anisotropic /
# combined overlap arms at the sigma ladder around the registered equal-mass
# floor. CPU-only (synthetic variant), n=150k to match the certified battery.
set -u
R=/home/jubooz/landscape_signatures
LOG=$R/v2_data/logs/b6_floor.log
say() { echo "[b6 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "start"
cd $R/graph_pipeline
env LANDSCAPE_VARIANT=synthetic OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python synthetic_validation.py \
  --datasets b6um_s18,b6um_s30,b6um_s55,b6an_s18,b6an_s30,b6an_s55,b6ua_s18,b6ua_s30,b6ua_s55 \
  --n 150000 --report-suffix b6 >> "$LOG" 2>&1
say "rc=$?"
say "done"
