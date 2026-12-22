#!/usr/bin/env bash
# Native 33x33 extraction of every cache shard (Goal 12 stage 2, card 1) after the crop cache is complete and the precision
# decision exists; resumable (rows.json per shard); the memory-gated queue is the entry.
set -uo pipefail
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33.log
say(){ echo "[native33-driver $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
until [ -f $OUT/crop_cache_receipt_biel.json ] && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -c "import json,sys; r=json.load(open('$OUT/crop_cache_receipt_biel.json')); sys.exit(0 if r['cached_rows']==r['matched_rows'] else 1)"; do sleep 60; done
say "crop cache complete"
until [ -f $OUT/run_manifest.json ] && /usr/bin/grep -q precision_decision $OUT/run_manifest.json; do sleep 30; done
say "precision decision: $(/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -c "import json; print(json.load(open('$OUT/run_manifest.json'))['precision_decision'])")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd $R && /home/jubooz/anaconda3/envs/dinotxt/bin/python -u graph_pipeline/attention_lane/native33/extract_native33.py >> "$LOG" 2>&1; rc=$?
say "extraction rc=$rc"
# completion marker only when every cache shard has a rows.json with n_done == rows (the certify run also writes run_finished, so that key is not the signal)
$PY - <<'PY2' && say "EXTRACTION_COMPLETE written" || say "extraction incomplete: no marker"
import json, glob, sys
from pathlib import Path
O = Path('/media/jubooz/DISK_3/biel_native33'); cache = sorted(O.glob('crops/biel_crops-*.index.parquet')); ok = 0
for c in cache:
    rj = O / f'tokens/{c.name.replace(".index.parquet", "")}.rows.json'
    if rj.exists():
        r = json.loads(rj.read_text()); ok += int(r.get('n_done') == r.get('rows') and r.get('rows', 0) > 0)
print('shards complete', ok, 'of', len(cache))
if ok == len(cache) and ok > 0: (O / 'EXTRACTION_COMPLETE').write_text(json.dumps(dict(shards=ok)))
else: sys.exit(1)
PY2
exit $rc
