#!/usr/bin/bash
# Once the post-fix9 chain has launched s36, stop it (it would otherwise run ONE score invocation from a
# single-line args file); the multi-root tail (post-score) takes over: score x2 -> s37.
cd /home/jubooz/landscape_signatures; L=v2_data/logs/post_sweep.log
until /usr/bin/grep -q "launched s36-region-sae" "$L"; do sleep 60; done
sleep 120; systemctl --user stop post-fix9; echo "[post-fix $(date '+%m-%d %H:%M:%S')] operator: post-fix9 parked after launching s36 — the multi-root score tail (post-score) continues: 8x8 -> DISK_2, 4x4 -> DISK_1 (int8, 0.8), then s37" >> "$L"
