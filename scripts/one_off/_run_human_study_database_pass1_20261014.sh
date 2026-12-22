#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/human_study_database_search_20261014.py --passes 2
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/human_study_database_photos_20261014.py --pass-no 1
