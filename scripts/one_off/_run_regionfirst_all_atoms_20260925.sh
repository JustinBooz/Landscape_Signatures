#!/usr/bin/bash
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
export SETTLE_S=90
cd "$REPO"
exec scripts/one_off/_gated_run.sh 40 vitl-all-atom-regionfirst-20260925 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/build_region_first_all_atoms.py run
