#!/usr/bin/env bash
# Wait for the exact completed region-first generation, then build/audit its
# separate dense geometry input. Both heavy stages enter the shared RAM gate.
set -euo pipefail
cd /home/jubooz/landscape_signatures
SOURCE=graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/complete.json
SERVICE=region-first-exterior-20260924.service
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while [ ! -s "$SOURCE" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "Region-first source ended without completion marker: $state" >&2; exit 1 ;;
  esac
done
"$PY" - "$SOURCE" <<'PYEOF'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['complete'] and r['rows']==16576564 and r['shards']==2028
print('source complete; eligible',r['eligible'],flush=True)
PYEOF
export SETTLE_S=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
bash scripts/one_off/_gated_run.sh 16 region-first-geometry-input \
  "$PY" scripts/one_off/prepare_region_first_geometry_variant.py run
bash scripts/one_off/_gated_run.sh 8 region-first-geometry-audit \
  "$PY" scripts/one_off/audit_region_first_geometry_variant.py
echo 'region-first geometry input + independent audit complete'
