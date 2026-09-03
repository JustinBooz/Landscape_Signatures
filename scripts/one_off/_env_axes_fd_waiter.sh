#!/usr/bin/bash
# Waits for the ViT-L patch stream to finish (PATCH_STREAM_CERTIFIED.marker present AND no
# vitl-patch* unit active), then hands the FD stage of the environment-axes lane to the
# gated queue (need 40 G: 2 views × 1M rows + gather).
set -u
R=/home/jubooz/landscape_signatures
M=$R/graph_pipeline/outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker
LOG=$R/v2_data/logs/env_axes.log
say() { echo "[env-axes-fd-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for $M + vitl-patch* units inactive ==="
while :; do
  if [ -f "$M" ] && ! systemctl --user list-units --no-legend --state=active 'vitl-patch*' | /usr/bin/grep -q .; then break; fi
  sleep 600
done
say "patch stream certified; handing FD to the gated queue (need 40G)"
exec /usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 40 env-axes-fd /usr/bin/bash "$R/scripts/one_off/_run_env_axes.sh" fd
