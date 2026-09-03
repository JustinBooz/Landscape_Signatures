#!/bin/bash
# One-shot nudge (2026-07-02): "DISK_1" (nvme2n1p1, 1,075 tars — covers ALL
# 1,050 previously-missing shards) was mounted MID-extraction-pass-1, so the
# driver's mount-change poll (armed only after pass 1) would never see it and
# the loop would wait at ~73% coverage for the 48h cap. Fix: wait for the
# in-flight extraction pass (+ its qc-metrics tail) to finish cleanly, then
# restart vlm-refresh — the fresh stage-4 pass indexes DISK_1 and reaches
# ~100% of resolvable. Safe: extraction is skip-existing per tar (covered tars
# are never reopened); all parquet writes are atomic.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline || exit 1
while pgrep -f "extract_archetype_images.py" >/dev/null 2>&1; do sleep 60; done
while pgrep -f "qc_archetype_images.py" >/dev/null 2>&1; do sleep 30; done
sleep 15
echo "[$(date '+%F %T')] nudge: extraction pass 1 finished — restarting vlm-refresh to index DISK_1 (1,075 tars)" | tee -a vlm_refresh.log
systemctl --user restart vlm-refresh
