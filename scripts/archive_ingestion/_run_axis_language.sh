#!/usr/bin/bash
# _run_axis_language.sh — sequenced: battery marker -> corpus term cache ->
# axis pole concepts. Artifact-gated, fail-loud.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$R/v2_data/logs/axis_language.log
say() { echo "[axis-lang $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== start ==="
while ! "$PY" -c "import sys; sys.path.insert(0,'$GP'); import legc_caption_concept as C; sys.exit(0 if C.marker_valid() else 1)"; do
  say "waiting for caption-concept battery re-certification"; sleep 300
done
CACHE=$R/v2_data/caption_campaign/caption_terms_cache.parquet
if [ ! -f "$CACHE" ]; then
  say "corpus extraction start"
  ( cd "$GP" && env OMP_NUM_THREADS=2 "$PY" legc_corpus_extract.py >> "$LOG" 2>&1 )
  rc=$?; say "corpus extraction rc=$rc"; [ $rc -ne 0 ] && exit 1
fi
say "axis concepts start"
( cd "$GP" && env OMP_NUM_THREADS=8 "$PY" legc_axis_concepts.py >> "$LOG" 2>&1 )
rc=$?; say "axis concepts rc=$rc"
say "=== done rc=$rc ==="
exit $rc
