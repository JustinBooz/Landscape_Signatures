#!/usr/bin/env bash
# Streaming Apple pipeline, overlapped (2026-09-30 19:45): staging of round k+1 runs while round k reprojects. Safe because
# the reprojection worklist is built from CLOSED staged shards (manifest written at close) and deletion requires every
# panorama of a shard in the reprojection ledger. Stage -> (reproject + delete) | stage next -> ...
set -uo pipefail
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; ACQ=$R/v2_data/biel_acquisition_20260930
PIX=/media/jubooz/Data_1/biel_acquisition_20260930; LOG=$R/v2_data/logs/biel_apple_pipeline.log; BA=$R/scripts/corpus_expansion/biel_acquisition
STAGE=/media/jubooz/DISK_3/biel_apple_staging; OLD=$PIX/apple_old_stage   # SSD staging (20:35); tars staged before the move stay on Data_1 and are read in place
export BIEL_APPLE_STAGING=$STAGE REPROJECT_OUT=$PIX/corrected_crops PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
say(){ echo "[apple-pipeline $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
stage(){ $PY $BA/fetch_async.py --source apple --limit 2000 --workers 24 --rps 24 >> "$LOG" 2>&1; }
left(){ $PY - <<'PY'
import pandas as pd, sys
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/corpus_expansion/biel_acquisition'); import fetch_async as A
d = A.reconcile('apple', A.load_status_merged('apple')); print(int(((d.status == 'candidate') | ((d.status == 'failed') & (pd.to_numeric(d.retries, errors='coerce').fillna(0) < 3))).sum()))
PY
}
reproject_and_delete(){
  $PY $BA/worklists.py --source apple >> "$LOG" 2>&1
  ( cd $R/scripts/archive_ingestion && $PY reproject_fix.py --source apple --worklist-parquet $ACQ/worklists/apple.parquet --apple-tar-dir $STAGE --apple-tar-dir $OLD --workers 8 --max-rps 8 >> "$LOG" 2>&1 ) || say "reprojection returned nonzero (requeued work is retried next round)"
  $PY - >> "$LOG" 2>&1 <<'PY'
import json
from pathlib import Path
PIX = Path('/media/jubooz/Data_1/biel_acquisition_20260930'); done = set()
dp = PIX / 'corrected_crops/apple/done_panos.txt'   # reproject_fix's ledger (pano|fov set per line)
if dp.exists():
    for line in dp.read_text().splitlines(): done.add(line.split('|')[0].strip())
STAGE = Path('/media/jubooz/DISK_3/biel_apple_staging'); OLD = PIX / 'apple_old_stage'
for m in sorted(STAGE.glob('biel-apple-*.manifest.json')):
    cands = [d / m.name.replace('.manifest.json', '.tar') for d in (STAGE, OLD)]; tar = next((t for t in cands if t.exists()), None)
    if tar is None: continue
    pids = {str(e['source_id']).split('_')[0] for e in json.loads(m.read_text())}
    if pids and pids <= done: tar.unlink(); print(f'[apple-pipeline] deleted staged {tar.name} ({len(pids)} panoramas reprojected)', flush=True)
    else: print(f'[apple-pipeline] kept {tar.name}: {len(pids - done)} of {len(pids)} panoramas not yet done', flush=True)
PY
}
say "overlapped pipeline start; candidates left: $(left)"
say "round 0: stage"; stage || { say "staging failed"; exit 1; }
for round in $(seq 1 400); do
  n=$(left); say "round $round: reproject staged shards | stage next 2000 (candidates left $n)"
  reproject_and_delete & rp=$!
  if [ "${n:-0}" -gt 0 ]; then stage; src=$?; else src=0; fi
  wait $rp
  [ "$src" -ne 0 ] && { say "staging failed rc=$src"; exit 1; }
  say "round $round done"
  [ "${n:-0}" -le 0 ] && break
done
reproject_and_delete; say "apple pipeline complete; candidates left: $(left)"
