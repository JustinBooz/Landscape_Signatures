#!/usr/bin/env bash
# gemma4 top-up on the SCENE-BACKFILL store (fd_atoms), run on the 5090 in parallel instead of queued behind
# molmo2 — the standing ruling of 2026-09-18 ("No just run Gemma on the 5090"), applied to the same situation:
# `_run_targeted_captions.sh` runs its families serially, so gemma4 would idle the 5090 from the moment the
# square-crop gemma4 lane ends until the fd_atoms molmo2 lane ends, roughly ten hours.
# Work: the converged re-selection is 236,068 frames, of which gemma4 has 99,321 from before convergence, so the
# top-up is 136,747. The lane skips every uid already in the store, so nothing is captioned twice.
# Note: `arm-empty_gemma4.DONE.json` was set aside on 2026-09-19 23:25 (kept as .pre_conv_2026-09-19). It was
# written by the PRE-convergence run and would have made the driver skip this arm entirely.
# Waits for the square-crop gemma4 lane to release the card. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
S=$REPO/v2_data/caption_campaign/targeted/fd_atoms
L=$REPO/v2_data/logs/targeted_captions_gemma4_fd.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID
say(){ echo "[gemma4-fd $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
free0(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' '; }
apps0(){ nvidia-smi --query-compute-apps=gpu_bus_id,process_name --format=csv,noheader 2>/dev/null \
  | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 0 | tr -d ' ')"; }
w=0
while [ "$(free0)" -lt 22000 ] || [ "$(apps0)" -ne 0 ]; do
  [ $((w % 1800)) -eq 0 ] && echo "[gemma4-fd $(date '+%m-%d %H:%M:%S')]   waiting for the 5090 (free $(free0) MiB, compute apps $(apps0)) (${w}s)" >> "$L"
  sleep 60; w=$((w + 60))
done
if [ -s "$S/captions/arm-empty_gemma4.DONE.json" ]; then say "gemma4 already complete on this store — nothing to do"; exit 0; fi
say "serving gemma4 on GPU 0 port 8791 for $S"
setsid /usr/bin/bash scripts/one_off/_serve_vllm.sh gemma4 0 8791 > "$S/.serve_gemma4.out" 2>&1 &
SRV=$!
for i in $(seq 1 130); do sleep 10; /usr/bin/grep -q HEALTHY "$S/.serve_gemma4.out" && break; kill -0 $SRV 2>/dev/null || break; done
/usr/bin/grep -q HEALTHY "$S/.serve_gemma4.out" || { say "ABORT: server not healthy"; kill -- -$SRV 2>/dev/null; exit 1; }
( cd graph_pipeline && env CAPTION_STORE="$S" /home/jubooz/anaconda3/envs/vlm_gemma4/bin/python \
    s30_serve_lane.py --model gemma4 --served-model google/gemma-4-12B-it --port 8791 --concurrency 6 ) >> "$L" 2>&1
rc=$?; kill -- -$SRV 2>/dev/null
say "lane END rc=$rc"
