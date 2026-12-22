#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export SETTLE_S=60 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/exterior_v1_existing
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
exec >> "$PWD/v2_data/logs/exterior_v1_existing_captions.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 20 exterior-v1-all-caption-stores "$PY" scripts/one_off/prepare_exterior_v1_existing_captions.py
cd graph_pipeline
if [ ! -f "$CAPTION_STORE/caption_terms_cache.parquet" ]; then
  bash ../scripts/one_off/_gated_run.sh 20 exterior-v1-all-stores-terms "$PY" legc_corpus_extract.py
fi
printf '%s\n' "$(date -Is) all-store frozen retained-content terms ready" > "$CAPTION_STORE/EXISTING_TERMS_DONE.marker"
