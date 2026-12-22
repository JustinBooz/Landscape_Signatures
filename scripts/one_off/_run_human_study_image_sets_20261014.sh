#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" -u scripts/one_off/human_study_image_nominee_profiles_20261014.py
"$PY" -u scripts/one_off/human_study_image_set_search_20261014.py
"$PY" -u scripts/one_off/human_study_image_finalist_photos_20261014.py
"$PY" -u scripts/one_off/human_study_reselection_context_20261013.py --ids-json outputs/human_study_20261001/image_discovery_reselection_20261014/FINALIST_IDS.json --out outputs/human_study_20261001/image_discovery_reselection_20261014/context
"$PY" -u scripts/one_off/human_study_image_finalist_geography_20261014.py
