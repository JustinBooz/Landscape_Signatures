#!/usr/bin/env bash
# Sequential s04 supervisor for the 5090 — the DISPLAY GPU.
#
# Why this exists. On 2026-08-05 07:2x the 7b_v2 kNN died at shard 8/17 with
#   Faiss assertion 'err == cudaSuccess' ... error 702 (the launch timed out and was terminated)
# `display_active=Enabled` on the 5090 (the 4090 is headless and has never faulted), so the X
# watchdog can kill a long FAISS kernel. There were no Xid or ECC errors and temps were normal:
# this is a WATCHDOG ABORT, not failing hardware, and it can recur on any long kernel there.
#
# The abort itself is survivable — s04 checkpoints after every shard, so only the in-flight
# shard is lost. What is NOT survivable is the aftermath: the unit exits, the fastest GPU goes
# idle, and nothing notices until a human looks. So this supervisor:
#   1. runs the remaining backbones on the 5090 STRICTLY SEQUENTIALLY (one GPU job at a time),
#   2. gates each on its FINAL ARTIFACTS, never on a marker or a unit's lifetime, so an
#      already-finished backbone is skipped and a crashed one is resumed from its checkpoint,
#   3. RETRIES a backbone that aborts, because a resumed run re-pays at most one shard.
#
# Priority: vjepa2_v2 (d=1664 -> only 7 shards, finishes a whole backbone fast) before the
# 9 shards remaining on 7b_v2.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
MAX_TRIES=${MAX_TRIES:-6}
G=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/{print $1; exit}')
[ -z "$G" ] && { echo "[s04-sup] no 5090 found"; exit 1; }

# variant : out-subdir : tag
# variant : out-subdir : tag : S04_MAX_SHARD_GB ("-" = default 16)
#
# aim_v2 is the THIRD lane so the 5090 never idles. It runs ~2 h/shard x 25 shards on the 4090
# (~2 days) while vjepa2 (7 shards) + 7B (9 left) finish on the 5090 in ~17 h — leaving the FAST
# card idle for ~22 h. This lane hands AIM over to the 5090 once the others are done.
# CRITICAL: it must keep S04_MAX_SHARD_GB=11. n_shards is baked into AIM's checkpoint (25); the
# default 16 would make it 17, invalidate the checkpoint and re-pay every completed shard. Eleven
# GB simply under-uses the 32 GB card, which is free.
LANES="vjepa2_v2:outputs_v2_vjepa2:native1664:- 7b_v2:outputs_v2_7b:native4096:- aim_v2:outputs_v2_aim:native4096:11"

_done() {  # all three k artifacts present => that backbone's kNN is finished
  local dir=$1 tag=$2
  for k in 50 100 200; do
    [ -s "$R/graph_pipeline/$dir/neighbors_k${k}_${tag}.npy" ] || return 1
    [ -s "$R/graph_pipeline/$dir/distances_k${k}_${tag}.npy" ] || return 1
  done
  return 0
}

_wait_gpu() {
  while nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$G"; do
    sleep 300
  done
}

_release_other_writer() {
  # Only ONE process may ever write a variant's checkpoint + output dir. AIM is running on the
  # 4090 under v2-s04-aim; stop it and wait for the process to actually exit before starting the
  # same variant here. It checkpoints per shard, so the handoff costs at most one shard.
  local unit=$1
  systemctl --user is-active --quiet "$unit" || return 0
  echo "[s04-sup] stopping $unit to take over its variant on the 5090 @ $(date -Is)"
  systemctl --user stop "$unit"
  for _ in $(seq 1 60); do
    systemctl --user is-active --quiet "$unit" || break
    sleep 10
  done
  while pgrep -f "LANDSCAPE_VARIANT=aim_v2.*run_pipeline.py --only 4" >/dev/null 2>&1; do sleep 10; done
  sleep 20   # let the GPU context tear down
}

for lane in $LANES; do
  V=${lane%%:*}; rest=${lane#*:}; DIR=${rest%%:*}; rest2=${rest#*:}; TAG=${rest2%%:*}; SGB=${rest2##*:}
  [ "$V" = "aim_v2" ] && _release_other_writer v2-s04-aim
  if _done "$DIR" "$TAG"; then
    echo "[s04-sup] $V: final kNN artifacts already present — skipping"
    continue
  fi
  try=0
  while [ "$try" -lt "$MAX_TRIES" ]; do
    try=$((try+1))
    echo "[s04-sup] $V: waiting for the 5090 (attempt $try/$MAX_TRIES) @ $(date -Is)"
    _wait_gpu
    if _done "$DIR" "$TAG"; then
      echo "[s04-sup] $V: finished by another lane while waiting — skipping"
      break
    fi
    echo "[s04-sup] $V: starting on 5090 @ $(date -Is) (shard_gb=${SGB})"
    if [ "$SGB" = "-" ]; then
      ( cd "$R/graph_pipeline" && env LANDSCAPE_VARIANT="$V" REDUCTION_TAG="$TAG" \
          CUDA_VISIBLE_DEVICES="$G" S04_MMAP_ACCUM=1 \
          "$P" run_pipeline.py --only 4 )
    else
      ( cd "$R/graph_pipeline" && env LANDSCAPE_VARIANT="$V" REDUCTION_TAG="$TAG" \
          CUDA_VISIBLE_DEVICES="$G" S04_MMAP_ACCUM=1 S04_MAX_SHARD_GB="$SGB" \
          "$P" run_pipeline.py --only 4 )
    fi
    rc=$?
    if _done "$DIR" "$TAG"; then
      echo "[s04-sup] $V: COMPLETE (rc=$rc) @ $(date -Is)"
      break
    fi
    echo "[s04-sup] $V: exited rc=$rc without final artifacts — resuming from checkpoint after a pause"
    sleep 120
  done
  _done "$DIR" "$TAG" || echo "[s04-sup] $V: STILL INCOMPLETE after $MAX_TRIES attempts — needs a human"
done
echo "[s04-sup] all 5090 lanes done @ $(date -Is)"
