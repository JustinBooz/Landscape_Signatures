#!/usr/bin/env bash
# Numerical sensitivity geometry only; no caption orientation or names.
set -euo pipefail
cd /home/jubooz/landscape_signatures
AUDIT=graph_pipeline/outputs_v2_vitl_regionfirst_geometry/audit.json
SERVICE=region-first-geometry-input-20260924.service
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while [ ! -s "$AUDIT" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "Geometry input ended without audit marker: $state" >&2; exit 1 ;;
  esac
done
"$PY" - "$AUDIT" <<'PYEOF'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['ok'] and r['full_uid_index_rows']==r['rows']
print('geometry identity audit complete; rows',r['rows'],flush=True)
PYEOF
export SETTLE_S=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
bash scripts/one_off/_gated_run.sh 20 region-first-axis-bundle \
  "$PY" scripts/one_off/prepare_region_first_axis_geometry.py run
AXES=/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_regionfirst_geometry/explanatory_axes_20260924
bash scripts/one_off/_run_dino_explanatory_axes.sh stats --out "$AXES"
bash scripts/one_off/_run_dino_explanatory_axes.sh fit --out "$AXES"
echo 'region-first numerical explanatory geometry complete'
