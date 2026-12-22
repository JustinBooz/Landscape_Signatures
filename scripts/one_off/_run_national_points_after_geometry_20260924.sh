#!/usr/bin/env bash
# National capture-point regionalization of the isolated signal, queued behind BOTH the city study and the primary geometry's admission
# (the geometry is the pivot, user 09-23 23:11; two kills by memory pressure on 09-24). Starts only when iso-geom-iso is past its gate
# has finished successfully, and all ten city completion receipts exist.
set -euo pipefail
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
L=$REPO/v2_data/logs/national_points_20260924.log; K=$REPO/graph_pipeline/wsf_v2_logs/iso_iso_p1.s03_04.log
say(){ echo "[national-points $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
# Admission to a geometry job is not its completion; service failure is not city success.
while systemctl --user is-active --quiet iso-geom-iso || systemctl --user is-active --quiet city-points; do sleep 30; done
if [ "$(systemctl --user show iso-geom-iso.service -p Result --value)" != success ] || [ "$(systemctl --user show iso-geom-iso.service -p ExecMainStatus --value)" != 0 ]; then
  say "REFUSED: primary geometry has no successful service result"
  exit 1
fi
if ! /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'CHECK'
import json
from pathlib import Path
root=Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_iso/city_regions_points_20260924')
cities=['zuerich','geneve','basel','lausanne','bern','winterthur','luzern','st_gallen','lugano','biel_bienne']
missing=[]
for city in cities:
    try: valid=json.loads((root/city/'complete.json').read_text()).get('complete') is True
    except (OSError,ValueError): valid=False
    if not valid: missing.append(city)
if missing: raise SystemExit('City completions absent: '+', '.join(missing))
CHECK
then
  say "REFUSED: all ten city completion receipts required"
  exit 1
fi
say "primary geometry finished successfully and all ten city receipts exist; entering national memory gate"
SETTLE_S=30 bash "$REPO/scripts/one_off/_gated_run.sh" 60 national-points nice -n 8 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python "$REPO/scripts/one_off/city_regions_points.py" --cities NATIONAL --point-m 25 --rung-cap 20000 --grf-lattice 3000 \
  --workers 4 --null 5 --out "$REPO/graph_pipeline/outputs_v2_vitl_iso/national_regions_points_20260924" >>"$L" 2>&1; say "rc=$?"
