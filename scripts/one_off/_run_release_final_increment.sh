#!/usr/bin/env bash
# Final release increment: after the phase-2 top-up captions land, rebuild term caches, image-level, window-level and
# atom associations once more, then the atlas; then say so.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 SETTLE_S=30 CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/release_terms.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
until /usr/bin/grep -aq "release captions p2 done" v2_data/logs/release_captions.log; do sleep 120; done
while systemctl --user is-active --quiet release-terms-20260927.service; do sleep 60; done   # the two-hourly loop must not overlap
echo "final increment start $(date -Is)"
bash scripts/one_off/_gated_run.sh 20 release-terms-final-extract "$PY" scripts/one_off/release_term_associations.py terms
bash scripts/one_off/_gated_run.sh 30 release-terms-final-image "$PY" scripts/one_off/release_term_associations.py image-level
bash scripts/one_off/_gated_run.sh 30 release-terms-final-window "$PY" scripts/one_off/release_term_associations.py window-level
"$PY" scripts/one_off/release_atlas.py build
echo "final increment done $(date -Is)"
