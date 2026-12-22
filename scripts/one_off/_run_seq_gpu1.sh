#!/usr/bin/env bash
# GPU 1 (4090) sequencer, 2026-09-21. Replaces the `molmo2-resume` waiter, which exited for good the moment it saw
# ANY caption driver running, so starting the scene backfill would have silently cancelled the square-crop resume.
# Order, strictly one after another on this card:
#   [1] wait for the AIM scene-dictionary fit to release GPU 1
#   [2] resume the square-crop (source 3) molmo2 lane via its registered driver -> its terms stage
#   [3] s37d name precision on the square-crop captions (CPU)
#   [3b] (removed 2026-09-21: the atom-seeded SAM stage is not this lane's product)
#   [4] wait for the scene extraction (`fd-extract`, ext4) to finish
#   [5] the scene backfill driver: identity re-check on the fresh images -> molmo2 -> (gemma4 skipped once the
#       parallel 5090 lane has finished it) -> forced lineage terms -> montages -> s47 region profiles
# Nothing here reads EXTERNAL_3 (wedged, F27): square-crop images and codes-free stages sit on DISK_1 / root, and
# the scene images are on root ext4. s37b is deliberately NOT run (F20 withdrew its bar; F26).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/seq_gpu1.log
RC=$REPO/v2_data/caption_campaign/targeted/region_crops; FD=$REPO/v2_data/caption_campaign/targeted/fd_atoms
export CUDA_DEVICE_ORDER=PCI_BUS_ID
say(){ echo "[seq-gpu1 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free1(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 | tr -d ' '; }
apps1(){ nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader 2>/dev/null | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 1 | tr -d ' ')"; }
w=0
while systemctl --user is-active --quiet sae-scene-conv-aim || [ "$(free1)" -lt 22000 ] || [ "$(apps1)" -ne 0 ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu1 $(date '+%m-%d %H:%M:%S')]   [1] waiting for GPU 1: aim fit $(systemctl --user is-active sae-scene-conv-aim), free $(free1) MiB, compute apps $(apps1) (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
say "=== [2] square-crop captions resume (molmo2 remainder, then terms) ==="
S36_TAG=conv /usr/bin/bash scripts/one_off/_run_region_crop_captions.sh >>"$LOG" 2>&1; rc=$?
say "square-crop driver rc=$rc; terms marker $([ -f "$RC/terms/REGION_CROP_TERMS_DONE.marker" ] && echo present || echo ABSENT)"
if [ -f "$RC/terms/REGION_CROP_TERMS_DONE.marker" ]; then
  say "=== [3] s37d name precision ==="
  /usr/bin/bash scripts/one_off/_gated_run.sh 30 s37d-conv env CAPTION_STORE=$RC S36_TAG=conv CUDA_VISIBLE_DEVICES= nice -n 10 \
    $PY graph_pipeline/s37d_name_precision.py run >>"$LOG" 2>&1 && say "s37d rc=0" || say "WARNING: s37d rc!=0"
else
  say "WARNING: no square-crop terms — s37d skipped; the scene backfill still proceeds (independent)"
fi
# [3b] REMOVED 2026-09-21 16:10. The atom-seeded SAM 3 stage (_run_native_seeds.sh) is not this lane's product:
# the user corrected the framing on 2026-09-21 (memory feedback_backbone_attention_not_atoms: the ViT-L/SAM 3 lane is
# the frozen backbone's own attention maps -> objects there -> names, SEPARATE from the SAE atoms). The 2026-09-21
# assessment also found the stage would crash (s40b:248) or exhaust memory (~180 GB index, no swap). It must not fire
# unattended. The certified atom-seed pass itself is kept as a different question. Re-add only on the user's word.
say "[3b] atom-seeded SAM stage NOT run: removed 2026-09-21 on the user's correction of the lane (backbone attention, not atoms)"
w=0
until [ -s "$FD/extract_report.json" ] && [ "$FD/extract_report.json" -nt "$FD/conv_selection.marker" ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu1 $(date '+%m-%d %H:%M:%S')]   [4] waiting for the scene extraction (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
say "=== [5] scene backfill (identity re-check -> molmo2 -> lineage terms -> montages -> s47) ==="
/usr/bin/bash scripts/one_off/_run_scene_backfill_conv.sh >>"$LOG" 2>&1 && say "scene backfill rc=0" || say "WARNING: scene backfill rc!=0"
say "=== SEQ-GPU1 DONE ==="
