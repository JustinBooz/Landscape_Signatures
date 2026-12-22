#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while systemctl --user is-active --quiet closer-view-photo-overlap-20260924.service; do sleep 30; done
exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/summarize_photographic_overlap_comparison.py
