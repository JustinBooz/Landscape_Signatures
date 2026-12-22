#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
marker=graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary/complete.json
while [ ! -f "$marker" ]; do
  if ! systemctl --user is-active --quiet full-region-summary-20260924.service; then
    echo 'Frame-summary service stopped without complete.json' >&2
    exit 1
  fi
  sleep 30
done
SETTLE_S=30 bash scripts/one_off/_gated_run.sh 8 full-region-distribution \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/summarize_region_evidence_distributions.py
