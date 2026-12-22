#!/usr/bin/bash
# Compare exact original rows only after the mixed-restored build attests completion.
set -euo pipefail
cd /home/jubooz/landscape_signatures
MARKER=graph_pipeline/outputs_v2_vitl_regionfirst_mixed_restored_20260925/complete.json
SERVICE=vitl-regionfirst-mixed-restored-build-20260925.service
while [ ! -s "$MARKER" ]; do
  state=$(systemctl --user show "$SERVICE" -p ActiveState --value)
  case "$state" in
    active|activating|deactivating) sleep 60 ;;
    *) echo "mixed-restored build ended without completion: $state" >&2; exit 1 ;;
  esac
done
exec /usr/bin/bash scripts/one_off/_gated_run.sh 25 vitl-mixed-restored-full-comparison \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/compare_mixed_restored_full_corpus.py run
