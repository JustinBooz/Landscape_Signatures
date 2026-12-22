#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/exterior_v1 CAPTION_NOTIFY=0 SETTLE_S=60 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
exec >> "$PWD/v2_data/logs/exterior_v1_caption_chain.log" 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
bash scripts/one_off/_gated_run.sh 12 exterior-v1-caption-crops "$PY" scripts/one_off/prepare_exterior_v1_captions.py run
# Gemma uses GPU0; geometry uses GPU1. Existing Molmo records of unchanged views remain descriptive evidence.
bash scripts/one_off/_gated_run.sh 45 exterior-v1-gemma env MODELS=gemma4 CONC=6 bash scripts/one_off/_run_targeted_captions.sh
