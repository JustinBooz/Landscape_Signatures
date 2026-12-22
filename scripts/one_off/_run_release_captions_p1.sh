#!/usr/bin/env bash
# Release caption lane, phase 1: the 49,842 retained-only rectangle views (exterior_v1 registration) captioned
# WHOLE by Gemma-4 (SERVE_LANE_PREPROCESS=whole; v2/release_20260927_registration.md §1), GPU 0, resumable.
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927_p1 CAPTION_NOTIFY=0 SETTLE_S=60 SERVE_LANE_PREPROCESS=whole
exec >> v2_data/logs/release_captions.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
echo "release captions p1 start $(date -Is)"
bash scripts/one_off/_gated_run.sh 45 release-captions-p1 env MODELS=gemma4 CONC=6 bash scripts/one_off/_run_targeted_captions.sh
echo "release captions p1 done $(date -Is)"
