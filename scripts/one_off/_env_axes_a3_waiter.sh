#!/usr/bin/bash
# Amendment 3 waiter: when the ViT-L GLOBAL gather is complete and the full-space term matrix
# exists, run stage fdt (gated 45 G: 2 views 1M × (4096 + 2048) + whitening), then stage fdp (30 G).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
L=$R/v2_data/logs/env_axes.log
say() { echo "[a3-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "=== armed: waiting for gather_report_global.json complete + text_full_matrix.npy ==="
while :; do
  if [ -s "$GP/outputs_v2_vitl/region_terms/text_full_matrix.npy" ] && [ -s "$GP/outputs_v2_vitl/cls_gather/gather_report_global.json" ] \
     && /usr/bin/grep -q '"complete": true' "$GP/outputs_v2_vitl/cls_gather/gather_report_global.json"; then break; fi
  sleep 300
done
say "inputs present; stage fdt → gated queue (45 G)"
/usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 60 env-axes-fdt /usr/bin/bash "$R/scripts/one_off/_run_env_axes.sh" fdt
say "fdt rc=$?; stage fdp → gated queue (30 G)"
/usr/bin/bash "$R/scripts/one_off/_gated_run.sh" 30 env-axes-fdp /usr/bin/bash "$R/scripts/one_off/_run_env_axes.sh" fdp
say "fdp rc=$?"
