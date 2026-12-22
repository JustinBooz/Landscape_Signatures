#!/usr/bin/env bash
# Streaming Apple pipeline (DECISIONS 2026-09-30, processing parity + storage): stage one shard of full-resolution faces in the
# corpus layout -> reproject with the corpus pass -> verify done -> delete the staged faces (manifest kept) -> repeat.
set -uo pipefail
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; ACQ=$R/v2_data/biel_acquisition_20260930
PIX=/media/jubooz/Data_1/biel_acquisition_20260930; LOG=$R/v2_data/logs/biel_apple_pipeline.log
export REPROJECT_OUT=$PIX/corrected_crops PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
say(){ echo "[apple-pipeline $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
for round in $(seq 1 400); do
  say "round $round: stage 2000 panoramas"
  $PY $R/scripts/corpus_expansion/biel_acquisition/fetch_async.py --source apple --limit 2000 --workers 24 --rps 24 >> "$LOG" 2>&1 || { say "staging failed"; exit 1; }
  left=$($PY - <<'PY'
import pandas as pd, sys
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/corpus_expansion/biel_acquisition'); import fetch_async as A
d = A.reconcile('apple', A.load_status_merged('apple')); print(int(((d.status == 'candidate') | ((d.status == 'failed') & (pd.to_numeric(d.retries, errors='coerce').fillna(0) < 3))).sum()))
PY
)
  $PY $R/scripts/corpus_expansion/biel_acquisition/worklists.py --source apple >> "$LOG" 2>&1
  say "reproject staged shards"
  ( cd $R/scripts/archive_ingestion && $PY reproject_fix.py --source apple --worklist-parquet $ACQ/worklists/apple.parquet --apple-tar-dir $PIX/apple --workers 8 --max-rps 8 >> "$LOG" 2>&1 ) || say "reprojection returned nonzero (worklist preserved)"
  # delete staged tars whose panoramas are all in the reprojection done ledger; keep the manifests
  $PY - >> "$LOG" 2>&1 <<'PY'
import json, glob, os
from pathlib import Path
PIX = Path('/media/jubooz/Data_1/biel_acquisition_20260930'); done = set()
dp = PIX / 'corrected_crops/apple/done_panos.txt'   # reproject_fix's ledger sits at the source level (pano|fov set per line)
if dp.exists():
    for line in dp.read_text().splitlines(): done.add(line.split('|')[0].strip())
for m in sorted((PIX / 'apple').glob('biel-apple-*.manifest.json')):
    tar = m.with_suffix('').with_suffix('.tar') if m.name.endswith('.manifest.json') else None; tar = PIX / 'apple' / m.name.replace('.manifest.json', '.tar')
    if not tar.exists(): continue
    pids = {str(e['source_id']).split('_')[0] for e in json.loads(m.read_text())}
    if pids and pids <= done: tar.unlink(); print(f'[apple-pipeline] deleted staged {tar.name} ({len(pids)} panoramas reprojected)', flush=True)
    else: print(f'[apple-pipeline] kept {tar.name}: {len(pids - done)} of {len(pids)} panoramas not yet done', flush=True)
PY
  say "round $round done; candidates left: $left"
  [ "${left:-0}" -le 0 ] && break
done
say "apple pipeline complete"
