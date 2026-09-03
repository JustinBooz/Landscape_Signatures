#!/bin/bash
# _run_reproject.sh <source>  — launch one reproject_fix source under systemd-run.
# Absolute conda path (systemd units don't inherit the interactive profile).
cd /home/jubooz/landscape_signatures || exit 1
exec /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/archive_ingestion/reproject_fix.py --source "$1" \
  >> "scripts/archive_ingestion/reproject_$1.log" 2>&1
