#!/usr/bin/env bash
# Frozen, resumable development scoring. Start as a persistent user unit.
set -euo pipefail
cd /home/jubooz/landscape_signatures
ZUG_PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ZUG_WORK=/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102
ZUG_COHORT="$ZUG_WORK/new_images/development002"
ZUG_LOG="$ZUG_COHORT/pipeline.log"
mkdir -p "$ZUG_COHORT"
exec >> "$ZUG_LOG" 2>&1
exec 8>"$ZUG_COHORT/.pipeline.lock"
flock -n 8 || { echo "This cohort pipeline already has an owner"; exit 2; }
phase() {
  local need=$1; local label=$2; shift 2
  local result=0
  echo "[$(date -u +%FT%TZ)] $label queued"
  bash scripts/one_off/_gated_run.sh "$need" "zug-development002-$label" "$@" || result=$?
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$label" "$result" >> "$ZUG_COHORT/phase_receipts.tsv"
  return "$result"
}
phase 8 prepare "$ZUG_PY" scripts/zug_wsl/new_images.py prepare \
  --capture-manifest "$ZUG_WORK/coverage_audit/20261102T213000Z/proposed_development002.parquet" \
  --include-panoramas --output "$ZUG_COHORT"
phase 12 national "$ZUG_PY" scripts/zug_wsl/new_images.py national-cpu --output "$ZUG_COHORT"
phase 64 native7b "$ZUG_PY" scripts/zug_wsl/new_images_native7b.py --cohort "$ZUG_COHORT" --card 5090
phase 16 comparison "$ZUG_PY" scripts/zug_wsl/development_summary.py --cohort "$ZUG_COHORT"
echo "[$(date -u +%FT%TZ)] Development pipeline complete; inspect receipts before interpreting results"
"$ZUG_PY" scripts/zug_wsl/report.py
