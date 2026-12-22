#!/usr/bin/env bash
# Biel Mapillary native frames under the corpus's expansion convention (processing parity, DECISIONS 2026-09-30):
# the expansion scraper itself (thumb_1024 verbatim, crop_version 0, sequence-level perspective gate, 10 m thinning,
# already-ingested exclusion, seeded order) run on a census subset = the national census rows of the Biel candidates.
set -uo pipefail
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PIX=/media/jubooz/Data_1/biel_acquisition_20260930; W=$PIX/expansion_crops/_wsc_work; LOG=$R/v2_data/logs/biel_mapillary_expansion.log
export WSC_CENSUS_DIR=$W/census WSC_WORK_DIR=$W WSC_OUT_ROOT=$PIX/expansion_crops/mapillary_expansion PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
# mapillary_census.py reads MAPILLARY_TOKEN from the environment at import; export it from the gitignored .env (never printed)
MAPILLARY_TOKEN="$(/usr/bin/grep -m1 '^MAPILLARY_TOKEN=' $R/.env | cut -d= -f2- | sed -e 's/^["'"'"']//' -e 's/["'"'"']$//')"; export MAPILLARY_TOKEN   # (the value contains '|': sourcing .env would run it as a pipeline)
[ -n "$MAPILLARY_TOKEN" ] || { echo 'no MAPILLARY_TOKEN in .env'; exit 1; }
say(){ echo "[biel-mapillary $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
cd $R/scripts/archive_ingestion
say "gate (national gate copied; unresolved Biel sequences resolved here)"
$PY mapillary_expansion_scrape.py --gate >> "$LOG" 2>&1 || { say "gate failed rc=$?"; exit 1; }
say "run"
$PY mapillary_expansion_scrape.py --run --workers 32 --min-free-gb 60 >> "$LOG" 2>&1; rc=$?
say "run rc=$rc (nonzero = requeued frames remain; rerun the driver)"
exit $rc
