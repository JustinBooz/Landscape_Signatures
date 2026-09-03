#!/bin/bash
# Webapp data refresh: HR kriged field rasters (+ optionally points/docs) + heroes.
# Launch:  systemd-run --user --unit=webapp-data-refresh -p ManagedOOMPreference=avoid \
#            bash /home/jubooz/landscape_signatures/webapp/_run_data_refresh.sh
# Logs:    webapp/data_refresh.log
set -euo pipefail
cd /home/jubooz/landscape_signatures/webapp
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=/home/jubooz/landscape_signatures/webapp/data_refresh.log
exec >"$LOG" 2>&1

$PY - <<'EOF'
import prepare_data as P
P.export_hr_fields()
if __import__("os").environ.get("REFRESH_ALL"):
    P.export_points_binary()
    P.export_extras()
EOF

$PY - <<'EOF'
import prepare_extras as X
X.export_heroes()
EOF

echo "WEBAPP_DATA_REFRESH_DONE rc=0"
