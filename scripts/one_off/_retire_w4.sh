#!/usr/bin/bash
# Retire the extra GPU-0 worker W4 at its next shard boundary (measured dual-worker gain on GPU 0 = 0).
cd /home/jubooz/landscape_signatures; L=v2_data/logs/vitl_patch_stream.log
n0=$(/usr/bin/grep -c '\[W4\] \[' $L)
until [ "$(/usr/bin/grep -c '\[W4\] \[' $L)" -gt "$n0" ]; do sleep 20; done
systemctl --user stop vitl-patch-W4; sleep 2; systemctl --user reset-failed vitl-patch-W4 2>/dev/null
echo "[vitl-run $(date '+%m-%d %H:%M:%S')] W4 retired by operator after shard completion (GPU 1 third worker gain measured 0: 17.7+14.5+14.5 = 46.7 vs ~46 with two; also starved the peer s07h of VRAM)" >> $L
