#!/bin/bash
# Study panorama scoring rerun (Claude, 2026-10-10; Codex's units failed at start on 2026-10-09 13:00/13:14 after the reboot:
# DISK_1 not yet mounted, then interp_common's anchor-variant guard). Same scripts and arguments; LANDSCAPE_VARIANT=7b_v2 satisfies
# the guard (the scripts read only explicit paths). Order: temporal spheres, non-temporal spheres, temporal displayed crops.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/pydeps_ftfy_20261010${PYTHONPATH:+:$PYTHONPATH}   # ftfy for the DINOv3 text tokenizer import (2026-10-10)
P=/media/jubooz/DISK_4/human_study_panel_design_20261009/sphere_faces
rc=0
$PY -u scripts/one_off/score_study_panorama_scenes_20261009.py test || exit 1
$PY -u scripts/one_off/score_study_panorama_scenes_20261009.py run --shortlist $P/temporal_manifest.json || rc=1
echo "[$(date -Iseconds)] temporal spheres rc=$rc"
$PY -u scripts/one_off/score_study_panorama_scenes_20261009.py run --shortlist $P/non_temporal_manifest.json || rc=1
echo "[$(date -Iseconds)] non-temporal spheres rc=$rc"
$PY -u scripts/one_off/score_study_temporal_images_20261009.py run --shortlist /media/jubooz/EXTERNAL_3/human_study_options_20261009/temporal/all_displayed_scoring_request.json || rc=1
echo "[$(date -Iseconds)] STUDY SCORING DONE rc=$rc"
exit $rc
