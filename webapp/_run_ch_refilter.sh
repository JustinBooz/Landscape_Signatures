#!/bin/bash
# Swiss-border occlusion refilter: points.bin, manifold sample, trace/boundary
# grids — drops every cross-border frame/cell (no non-CH data on any map).
# Launch:  systemd-run --user --unit=webapp-ch-refilter -p ManagedOOMPreference=avoid \
#            bash /home/jubooz/landscape_signatures/webapp/_run_ch_refilter.sh
set -euo pipefail
cd /home/jubooz/landscape_signatures/webapp
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=/home/jubooz/landscape_signatures/webapp/ch_refilter.log
exec >"$LOG" 2>&1

$PY - <<'EOF'
import prepare_data as P
P.export_grid()          # trace/boundary cells, CH-only
P.export_axes_grid()     # per-cell axis arrays follow the filtered grid
P.export_manifold()      # geographic sample, CH-only
P.export_points_binary() # points.bin v3, CH-only
EOF

echo "CH_REFILTER_DONE rc=0"
