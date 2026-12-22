#!/usr/bin/bash
# Resume-safe dependent full-corpus frame summary after the exact region evidence map.
set -euo pipefail
cd /home/jubooz/landscape_signatures
marker=graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/complete.json
while [ ! -f "$marker" ]; do
  if ! systemctl --user is-active --quiet full-region-evidence-20260924.service; then
    echo 'Region evidence service stopped without complete.json' >&2
    exit 1
  fi
  sleep 30
done
SETTLE_S=30 bash scripts/one_off/_gated_run.sh 8 full-region-summary \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/summarize_full_corpus_region_evidence.py run
