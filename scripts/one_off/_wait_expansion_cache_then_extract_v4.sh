#!/usr/bin/env bash
# Follow-up built into the chain (2026-10-01 13:05): when the expansion-row scanners (unit biel-native33-expansion-scan) end with the
# crop cache complete at 37,824 rows, and the arm-B unit has released card 1, extract the new cache shards with the existing
# native-33 extraction driver (card 1, resumable per shard, tf32 as certified) through the memory-gated queue. Token stores are
# NOT rebuilt here: the running arms read them; rebuilding them for the 37,824 rows is a separate, later stage.
R=/home/jubooz/landscape_signatures; LOG=$R/v2_data/logs/biel_native33.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say(){ echo "[native33-extract-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "armed: waiting for the expansion scanners"
until ! systemctl --user is-active --quiet biel-native33-expansion-scan; do sleep 300; done
if ! $PY -c "import json,sys; r=json.load(open('/media/jubooz/DISK_3/biel_native33/crop_cache_receipt_biel.json')); sys.exit(0 if r.get('cached_rows')==r.get('matched_rows')==37824 else 1)"; then
  say "scanners ended but the cache receipt is not complete at 37,824 rows; no extraction (inspect crop_cache_receipt_biel.json)"; exit 1; fi
say "cache complete at 37,824 rows; waiting for card 1 (arm-B unit)"
until ! systemctl --user is-active --quiet biel-exp2-armB4; do sleep 300; done
until [ -f /home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_native33_biel33_20261001/HOLDOUTS_RC ] && [ "$(cat /home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_native33_biel33_20261001/HOLDOUTS_RC)" = 0 ]; do sleep 300; done   # arm D hold-outs own card 1 (user go 13:19); extraction follows them
say "card 1 free; extraction driver enters the gated queue"
cd $R && exec bash scripts/one_off/_gated_run.sh 16 biel-native33-extract2 bash scripts/one_off/_run_native33_extract.sh
