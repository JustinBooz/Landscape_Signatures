#!/usr/bin/env bash
# Study panel re-selection with surroundings windows inside Switzerland (user 2026-10-10 18:21 "Window inside CH"; Claude).
# The run-4 selection is kept as selection_run4_superseded (two of its sites lay in France and Germany, where the Swiss-register
# surroundings read as empty). Selector -> images -> diagnostics -> review page; same code paths as run 4 plus the border rule.
set -euo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
B=/media/jubooz/DISK_4/study_panel_20261010
if [ -d $B/selection ] && [ ! -d $B/selection_run4_superseded ]; then mv $B/selection $B/selection_run4_superseded; fi
mkdir -p $B/selection
echo "[$(date -Iseconds)] selector"; $PY -u scripts/one_off/study_panel_selector_20261010.py
echo "[$(date -Iseconds)] images"; $PY -u scripts/one_off/study_panel_images_20261010.py
echo "[$(date -Iseconds)] diagnostics"; $PY -u scripts/one_off/study_panel_diagnostics_20261010.py
echo "[$(date -Iseconds)] review page"; $PY -u scripts/one_off/study_panel_review_page_20261010.py
echo "[$(date -Iseconds)] done"
