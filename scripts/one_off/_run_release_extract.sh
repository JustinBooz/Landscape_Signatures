#!/usr/bin/env bash
# Extract the 66,832 release parents (atlas decile + region photographs) with three stream readers.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927
exec >> v2_data/logs/release_extract.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
echo "release extract start $(date -Is)"
pids=(); for i in 0 1 2; do "$PY" scripts/one_off/release_extract_images.py worker --worker $i --workers 3 & pids+=("$!"); sleep 5; done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[[ $rc -eq 0 ]] || { echo "FAILED: an extract worker exited non-zero $(date -Is)"; exit 1; }
"$PY" scripts/one_off/release_extract_images.py finalize
echo "release extract complete $(date -Is)"
