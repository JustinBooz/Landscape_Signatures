#!/usr/bin/env bash
# GPU 1 (4090) sequencer, 2026-09-21 20:25 — replaces `_run_seq_gpu1b.sh`. AIM was stopped unconverged at the user's
# ruling ("b please", ~20:18; centred, rescaled refits of AIM and V-JEPA2 later), so gpu1b went straight to the scene
# backfill, whose caption driver (`_run_targeted_captions.sh`) started its OWN 7B identity check at 20:20:48 behind a
# 40 G RAM guard: the same ~55 GB load that was OOM-killed at 20:02. Stopped at 20:20:52 before the load grew. Now:
#   [1] wait for the identity certificate that seq-gpu0b produces (identity_check.json passing and newer than the
#       extraction report); if seq-gpu0b is no longer running without having produced it, fall through: the caption
#       driver will run its own check, now behind RAM_NEED_G=62;
#   [2] wait until GPU 1 has >= 22 GB free and no compute process;
#   [3] the scene backfill driver (molmo2 on GPU 1; gemma4 skipped once the 5090 lane is complete, else it waits for
#       GPU 0; lineage terms; montages; s47 region profiles), with RAM_NEED_G=62 exported to its identity guard.
# Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/seq_gpu1.log
FD=$REPO/v2_data/caption_campaign/targeted/fd_atoms
export CUDA_DEVICE_ORDER=PCI_BUS_ID RAM_NEED_G=62
say(){ echo "[seq-gpu1c $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free1(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 | tr -d ' '; }
apps1(){ nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader 2>/dev/null | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 1 | tr -d ' ')"; }
passed(){ [ -s "$FD/identity_check.json" ] && [ -s "$FD/extract_report.json" ] && [ "$FD/identity_check.json" -nt "$FD/extract_report.json" ] \
          && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$FD/identity_check.json"; }
say "=== seq-gpu1c start (replaces seq-gpu1b: its caption driver's identity check was stopped before it could OOM) ==="
w=0
until passed || ! systemctl --user is-active --quiet seq-gpu0b; do
  [ $((w % 1800)) -eq 0 ] && echo "[seq-gpu1c $(date '+%m-%d %H:%M:%S')]   [1] waiting for seq-gpu0b's identity certificate (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
passed && say "[1] identity PASS present: $(tr -d '\n ' < "$FD/identity_check.json")" \
       || say "WARNING [1] seq-gpu0b ended without a passing identity certificate; the caption driver runs its own check behind RAM_NEED_G=$RAM_NEED_G"
w=0
while [ "$(free1)" -lt 22000 ] || [ "$(apps1)" -ne 0 ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu1c $(date '+%m-%d %H:%M:%S')]   [2] waiting for GPU 1: free $(free1) MiB, compute apps $(apps1) (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
say "=== [3] scene backfill (molmo2 -> lineage terms -> montages -> s47), RAM_NEED_G=$RAM_NEED_G ==="
/usr/bin/bash scripts/one_off/_run_scene_backfill_conv.sh >>"$LOG" 2>&1 && say "scene backfill rc=0" || say "WARNING: scene backfill rc!=0"
say "=== SEQ-GPU1C DONE ==="
