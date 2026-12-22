#!/usr/bin/env bash
# When the Bing reprojection releases Data_1, cache the 7,824 Mapillary-expansion rows from their tars (streaming reads, two
# scanners); the cache receipt is rewritten by the scanner when cached_rows == 37,824 (the extraction driver then extracts the
# new shards on its next invocation).
R=/home/jubooz/landscape_signatures; LOG=$R/v2_data/logs/biel_native33.log
until ! systemctl --user is-active --quiet biel-reproject-bing; do sleep 300; done
echo "[expansion-scan $(date '+%m-%d %H:%M:%S')] Bing finished; scanning the expansion tars" >> "$LOG"
cd $R; for w in 0 1; do OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python graph_pipeline/attention_lane/native33/crop_cache.py --worker $w/2 >> "$LOG" 2>&1 & done; wait
echo "[expansion-scan $(date '+%m-%d %H:%M:%S')] scanners done" >> "$LOG"
