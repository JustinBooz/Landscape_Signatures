#!/bin/bash
# Stage-1 spatial record, level W4 (R = 800 m, national 2 m DSM), pass 0 = densest window per 1-km cell
# (user rulings 2026-09-05 / 09-10 / 09-11; "let's get going" 2026-09-15). One unit, three steps, each resumable:
#   1. certified encode_windows re-run at W4 on the seven extent-test tiles, tag _natdsm2 (today's raster);
#   2. record_stream --identity: structure exact; features within the certified code's own run-to-run band
#      (the Utonia GridSample is 'train'-mode random; the builder seeds per window, encode_windows never did) -> marker;
#   3. record_stream --pass 0 --levels 4 (38,203 windows, ~7.4 GPU-h) -> EXTERNAL_3/v2_spatial/records/level_W4/.
# GPU 0 (5090) -> env spatial3d_cu128. Launch ONLY via _gated_run.sh under systemd-run (ManagedOOMPreference=avoid).
export PYTHONPATH=/home/jubooz/landscape_signatures/tools/sonata:/home/jubooz/landscape_signatures/tools/Concerto:/home/jubooz/landscape_signatures/tools/Utonia
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${GPU:-0}; ENV=${ENV:-spatial3d_cu128}   # one env for every card (2026-09-16: the spatial3d env is a different instrument — identity FAIL on the 4090)
PY=/home/jubooz/anaconda3/envs/$ENV/bin/python
cd /home/jubooz/landscape_signatures/v2/spatial || exit 1
echo "=== $(date '+%F %T') record stream W4 start (GPU $GPU, env $ENV)"
for T in 2559-1142 2500-1117 2611-1266 2757-1260 2817-1186 2719-1081 2623-1096; do
  for TAG in _natdsm2 _natdsm2b; do   # two unseeded runs of the certified code: the second gives its run-to-run band
    CUDA_VISIBLE_DEVICES=$GPU $PY encode_windows.py --encoder utonia --cycle 2024 --level 4 --tile $T --tag $TAG 2>&1 | /usr/bin/grep --line-buffered -vE 'Warning|warn'
    echo "=== $(date '+%F %T') encode_windows $T $TAG rc=${PIPESTATUS[0]}"
  done
done
CUDA_VISIBLE_DEVICES=$GPU $PY record_stream.py --identity --ref-tag _natdsm2 --ref-tag2 _natdsm2b 2>&1 | /usr/bin/grep --line-buffered -vE 'Warning|warn'
rc=${PIPESTATUS[0]}; echo "=== $(date '+%F %T') IDENTITY_END rc=$rc"
[ $rc -ne 0 ] && { echo "=== identity FAILED — pass 0 not started"; exit $rc; }
CUDA_VISIBLE_DEVICES=$GPU $PY record_stream.py --pass 0 --levels 4 2>&1 | /usr/bin/grep --line-buffered -vE 'Warning|warn'
rc=${PIPESTATUS[0]}; echo "=== $(date '+%F %T') RECORD_W4_PASS0_END rc=$rc"; exit $rc
