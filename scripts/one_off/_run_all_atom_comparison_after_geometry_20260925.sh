#!/usr/bin/env bash
# Exact matched-row comparison after the all-atom geometry identity audit.
set -euo pipefail
cd /home/jubooz/landscape_signatures
MARKER=graph_pipeline/outputs_v2_vitl_regionfirst_all_atom_geometry/audit.json
SERVICE=vitl-all-atom-geometry-repaired-20260925.service
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while [ ! -s "$MARKER" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "All-atom geometry audit did not complete: $state" >&2; exit 1 ;;
  esac
done
"$PY" - "$MARKER" <<'PYEOF'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['ok'] and r['rows']==15903632
print('all-atom geometry audit complete',flush=True)
PYEOF
export SETTLE_S=60 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
exec scripts/one_off/_gated_run.sh 20 vitl-all-atom-full-comparison-20260925 \
  "$PY" scripts/one_off/compare_all_atom_region_first_full_corpus.py run
