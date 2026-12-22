#!/usr/bin/env bash
# Second molmo2 lane on the 5090 once gemma4 has finished the scene backfill (user 2026-09-21 21:10: "make sure that we
# are sequencing the caption backfill such that it finishes as quickly as possible. i.e.--once gemma finishes, move molmo
# over to the 5090, if that helps"). Measured 21:13: gemma4 2.15 frames/s on the 5090 (445,851 to do, ~58 h); molmo2
# 1.27 frames/s on the 4090 (459,053 to do, ~100 h alone). When gemma4 ends, ~196k molmo2 frames remain; a second lane
# on the 5090 cuts the finish from ~100 h to roughly 75 h.
# The first molmo2 lane (the scene-backfill driver's, GPU 1, port 8793) was restarted at 21:14 on the lane client that
# re-reads the store's caption records before every 64-uid chunk; this second lane runs the same client with --reverse,
# so the two work from opposite ends and skip what the other has written (per-uid seeds make a rare overlap identical).
#   [1] wait: gemma4 DONE on the fd_atoms store, seq-gpu0b ended, GPU 0 >= 22 GB free with no compute process
#   [2] skip if molmo2 is already DONE
#   [3] serve molmo2 on GPU 0 port 8794 with the registered campaign args (_serve_vllm.sh), wait HEALTHY
#   [4] lane: s30_serve_lane.py --model molmo2 --port 8794 --concurrency 6 --reverse; on a server death, retry (5 attempts)
# The driver's own lane on GPU 1 is untouched and still owns the store's completion (DONE, terms cache, profiles).
# Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
S=$REPO/v2_data/caption_campaign/targeted/fd_atoms
LOG=$REPO/v2_data/logs/targeted_captions_molmo2_gpu0.log
PYV=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
export CAPTION_STORE=$S CAPTION_SAMPLE=$S/sample.parquet LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 PYTHONUNBUFFERED=1 \
       CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
say(){ echo "[molmo2-gpu0 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free0(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' '; }
apps0(){ nvidia-smi --query-compute-apps=gpu_bus_id,process_name --format=csv,noheader 2>/dev/null \
  | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 0 | tr -d ' ')"; }
say "=== armed: second molmo2 lane on the 5090 after gemma4 ==="
w=0
until [ -s "$S/captions/arm-empty_gemma4.DONE.json" ] && ! systemctl --user is-active --quiet seq-gpu0b \
      && [ "$(free0)" -ge 22000 ] && [ "$(apps0)" -eq 0 ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[molmo2-gpu0 $(date '+%m-%d %H:%M:%S')]   [1] waiting for gemma4 to finish (DONE $([ -s "$S/captions/arm-empty_gemma4.DONE.json" ] && echo yes || echo no), seq-gpu0b $(systemctl --user is-active seq-gpu0b), GPU 0 free $(free0) MiB) (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
if [ -s "$S/captions/arm-empty_molmo2.DONE.json" ]; then say "[2] molmo2 already DONE — nothing to do"; exit 0; fi
say "[1] gemma4 done ($(cat "$S/captions/arm-empty_gemma4.DONE.json")); GPU 0 free $(free0) MiB"
for attempt in 1 2 3 4 5; do
  say "[3] attempt $attempt: serving molmo2 on GPU 0 port 8794"
  setsid /usr/bin/bash scripts/one_off/_serve_vllm.sh molmo2 0 8794 "$REPO/v2_data/logs/serve_molmo2_gpu0.log" > "$S/.serve_molmo2_gpu0.out" 2>&1 &
  SRV=$!
  for i in $(seq 1 130); do sleep 10; /usr/bin/grep -q HEALTHY "$S/.serve_molmo2_gpu0.out" && break; kill -0 $SRV 2>/dev/null || break; done
  if ! /usr/bin/grep -q HEALTHY "$S/.serve_molmo2_gpu0.out"; then say "  server not healthy (attempt $attempt)"; kill -- -$SRV 2>/dev/null; sleep 60; continue; fi
  say "[4] lane (reverse) on port 8794"
  ( cd graph_pipeline && "$PYV" s30_serve_lane.py --model molmo2 --served-model allenai/Molmo2-O-7B --port 8794 --concurrency 6 --reverse ) >> "$LOG" 2>&1; rc=$?
  kill -- -$SRV 2>/dev/null; sleep 20
  [ $rc -eq 0 ] && { say "second molmo2 lane rc=0"; break; }
  [ -s "$S/captions/arm-empty_molmo2.DONE.json" ] && { say "molmo2 DONE (rc=$rc)"; break; }
  say "  lane rc=$rc (attempt $attempt) — server retry"
done
say "=== second molmo2 lane ended; the driver's lane on GPU 1 completes the store (DONE, terms cache, profiles) ==="
