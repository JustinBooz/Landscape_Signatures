#!/usr/bin/env bash
# National capture-point regionalization of the isolated signal (user 2026-09-24 ~10:05: the capture-point route "should be an option for
# the national regionalization as well"), queued behind the city study. 25 m points (2.09 M), rung cap 20,000 (regions of >= ~100 points),
# smooth-field null on a lattice of <= 3,000 cells per side (~117 m), 5 draws; all recorded with the run. CPU only, memory-gated.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
L=$REPO/v2_data/logs/national_points_20260924.log
say(){ echo "[national-points $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
while systemctl --user is-active --quiet city-points; do sleep 120; done
if ! /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'PY'
import json
from pathlib import Path
root = Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_iso/city_regions_points_20260924')
cities = ['zuerich', 'geneve', 'basel', 'lausanne', 'bern', 'winterthur', 'luzern', 'st_gallen', 'lugano', 'biel_bienne']
missing = []
for city in cities:
    path = root / city / 'complete.json'
    try:
        ok = json.loads(path.read_text()).get('complete') is True
    except (OSError, ValueError):
        ok = False
    if not ok:
        missing.append(city)
if missing:
    raise SystemExit('City completions absent: ' + ', '.join(missing))
PY
then
  say "REFUSED: city service stopped without all ten completion receipts; national run not launched"
  exit 1
fi
say "city study finished; starting the national capture-point run (25 m, rung cap 20000, 5 null draws)"
SETTLE_S=30 bash "$REPO/scripts/one_off/_gated_run.sh" 60 national-points nice -n 8 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python "$REPO/scripts/one_off/city_regions_points.py" --cities NATIONAL --point-m 25 --rung-cap 20000 --grf-lattice 3000 \
  --workers 4 --null 5 --out "$REPO/graph_pipeline/outputs_v2_vitl_iso/national_regions_points_20260924" >>"$L" 2>&1; say "rc=$?"
