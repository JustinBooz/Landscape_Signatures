#!/usr/bin/env bash
# Full-data topology/clusterability sensitivity after audited input and PCA.
set -euo pipefail
cd /home/jubooz/landscape_signatures
SERVICE=region-first-axis-geometry-20260924.service
ROOT=graph_pipeline/outputs_v2_vitl_regionfirst_geometry
FIT=$ROOT/explanatory_axes_20260924/fit.done.json
AUDIT=$ROOT/audit.json
while [ ! -s "$FIT" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "Numerical axis service ended without fit: $state" >&2; exit 1 ;;
  esac
done
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - "$FIT" "$AUDIT" <<'PYEOF'
import json,sys
fit=json.load(open(sys.argv[1])); audit=json.load(open(sys.argv[2]))
assert fit['products'] and audit['ok'] and audit['full_uid_index_rows']==audit['rows']
print('audited dense input and numerical PCA ready',flush=True)
PYEOF
export SETTLE_S=300
exec bash scripts/one_off/_gated_run.sh 100 region-first-full-geometry \
  /usr/bin/bash scripts/one_off/_run_isolated_geometry_20260924.sh regionfirst full 0
