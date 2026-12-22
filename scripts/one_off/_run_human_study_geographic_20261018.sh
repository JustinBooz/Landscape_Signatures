#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
exec >> v2_data/logs/human_study_geographic_20261018.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/human_study_geographic_options_20261018.py prepare
"$PY" scripts/one_off/human_study_geographic_options_20261018.py one
