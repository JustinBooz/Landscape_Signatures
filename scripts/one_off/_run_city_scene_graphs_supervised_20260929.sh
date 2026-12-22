#!/usr/bin/env bash
# Supervised city extraction on one card: cleans poisoned shards (sticky CUDA failures) before each attempt, runs the
# extractor, and kills it as soon as a newly written receipt carries CUDA-failed rows; up to 6 attempts.
# Usage: _run_city_scene_graphs_supervised_20260929.sh <pci_card> <shard_range a:b>
set -u
R=/home/jubooz/landscape_signatures; PYD=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
LOG=$R/v2_data/logs/city_scene_graphs_card$1.log
say(){ echo "[supervisor card $1 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
for attempt in 1 2 3 4 5 6; do
  $PYD $R/scripts/one_off/city_scene_graphs_cleanup.py "$ROOTDIR" >> "$LOG" 2>&1
  say "attempt $attempt start"
  bash $R/scripts/one_off/_run_city_scene_graphs_20260929.sh "$1" "$2" >> "$LOG" 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    sleep 120
    poisoned=$($PYD - "$ROOTDIR" <<'PY'
import json,glob,os,sys,time
root=sys.argv[1]; n=0
for f in glob.glob(os.path.join(root,'store','*.receipt.json')):
    if time.time()-os.path.getmtime(f)>400: continue
    r=json.load(open(f))
    if r.get('failed',0)>0 and r.get('ok',0)==0: n+=1
print(n)
PY
)
    if [ "${poisoned:-0}" -gt 0 ]; then say "poisoned receipts detected ($poisoned); killing extractor"; kill $PID; sleep 5; kill -9 $PID 2>/dev/null; break; fi
  done
  wait $PID; rc=$?
  say "attempt $attempt ended rc=$rc"
  left=$($PYD - "$ROOTDIR" "$2" <<'PY'
import json,glob,os,sys,pandas as pd
root,rng=sys.argv[1],sys.argv[2]; a,b=[int(v) for v in rng.split(':')]
sh=pd.read_parquet('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/shards_U8E8.parquet'); stems=sorted(s.replace('.pt','') for s in sh.index)[a:b]
cand=pd.read_parquet(os.path.join(root,'candidates.parquet')); need=set(s.replace('.pt','') for s in cand.embedding_file.unique())
done=set(os.path.basename(f).removesuffix('.receipt.json') for f in glob.glob(os.path.join(root,'store','*.receipt.json')))
print(len([s for s in stems if s in need and s not in done]))
PY
)
  say "shards left in range: $left"
  [ "${left:-1}" -eq 0 ] && exit 0
done
exit 1
