#!/usr/bin/env bash
# Release §5: rebuild the linked atlas every 30 min while release units run; boundaries once both 1-km reruns exist.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/release_atlas.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
for i in $(seq 1 96); do
  if [[ -s $G/spatial_regions/regions_complete.json && -s $G/spatial_regions_r1024/regions_complete.json && ! -s $G/release_20260927/boundaries/complete.json ]]; then "$PY" scripts/one_off/release_atlas.py boundaries || echo "boundaries FAILED $(date -Is)"; fi
  "$PY" scripts/one_off/release_atlas.py build || echo "build FAILED $(date -Is)"
  active=$(systemctl --user list-units --type=service --state=running --no-legend | /usr/bin/grep -cE "release-|local-axes|spatial-field-regions-(release|adaptive)")
  [[ $active -eq 0 ]] && { "$PY" scripts/one_off/release_atlas.py build; echo "atlas loop: no release units running, final build $(date -Is)"; break; }
  sleep 1800
done
