#!/usr/bin/env bash
# Build and audit the dense numerical sensitivity input after exact source completion.
set -euo pipefail
cd /home/jubooz/landscape_signatures
SOURCE=graph_pipeline/outputs_v2_vitl_regionfirst_all_atoms_20260925/complete.json
SERVICE=vitl-all-atom-regionfirst-20260925.service
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while [ ! -s "$SOURCE" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "All-atom source ended without completion: $state" >&2; exit 1 ;;
  esac
done
"$PY" - "$SOURCE" <<'PYEOF'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['complete'] and r['rows']==16576564 and r['shards']==2028
assert r['eligible']==15903632
print('all-atom source complete',flush=True)
PYEOF
export SETTLE_S=60 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
bash scripts/one_off/_gated_run.sh 24 vitl-all-atom-geometry-input-20260925 \
  "$PY" scripts/one_off/prepare_all_atom_region_first_geometry_variant.py run
bash scripts/one_off/_gated_run.sh 12 vitl-all-atom-geometry-audit-20260925 \
  "$PY" scripts/one_off/audit_all_atom_region_first_geometry_variant.py
echo 'all-atom geometry input and independent audit complete'
