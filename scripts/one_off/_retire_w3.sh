#!/usr/bin/bash
# Retire the extra GPU-0 worker W3 at its next shard boundary (measured dual-worker gain on GPU 0 = 0).
cd /home/jubooz/landscape_signatures; L=v2_data/logs/vitl_patch_stream.log
n0=$(/usr/bin/grep -c '\[W3\] \[' $L)
until [ "$(/usr/bin/grep -c '\[W3\] \[' $L)" -gt "$n0" ]; do sleep 20; done
systemctl --user stop vitl-patch-W3; sleep 2; systemctl --user reset-failed vitl-patch-W3 2>/dev/null
echo "[vitl-run $(date '+%m-%d %H:%M:%S')] W3 retired by operator after shard completion (GPU 0 dual-worker gain measured 0; W2 on GPU 1 kept, +18%)" >> $L
