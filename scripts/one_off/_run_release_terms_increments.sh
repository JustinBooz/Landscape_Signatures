#!/usr/bin/env bash
# Release §1 increments: every 2 h while caption lanes run (and once after phase 2 is done), rebuild the term
# caches of the release stores with the certified extractor and recompute the image-level (and, once phase-2
# windows exist, window-level + atom) associations. Each run overwrites the previous increment.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 SETTLE_S=30 CUDA_VISIBLE_DEVICES=""
exec >> v2_data/logs/release_terms.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=v2_data/logs/release_captions.log
echo "terms increments armed $(date -Is)"
$PY scripts/one_off/release_term_associations.py battery || exit 1
until [[ $(wc -l < v2_data/caption_campaign/targeted/release_20260927_p1/captions/arm-empty_gemma4.jsonl 2>/dev/null || echo 0) -ge 15000 ]]; do sleep 300; done
while true; do
  echo "terms increment start $(date -Is)"
  bash scripts/one_off/_gated_run.sh 20 release-terms-extract "$PY" scripts/one_off/release_term_associations.py terms || echo "extractor FAILED $(date -Is)"
  bash scripts/one_off/_gated_run.sh 30 release-terms-image "$PY" scripts/one_off/release_term_associations.py image-level || echo "image-level FAILED $(date -Is)"
  if [[ -s v2_data/caption_campaign/targeted/release_20260927_p2/caption_terms_cache.parquet ]]; then
    bash scripts/one_off/_gated_run.sh 30 release-terms-window "$PY" scripts/one_off/release_term_associations.py window-level || echo "window-level FAILED $(date -Is)"
  fi
  echo "terms increment done $(date -Is)"
  /usr/bin/grep -q "release captions p2 done" $L && break
  sleep 7200
done
echo "terms increments complete $(date -Is)"
