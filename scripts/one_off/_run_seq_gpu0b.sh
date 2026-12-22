#!/usr/bin/env bash
# GPU 0 (5090) sequencer, 2026-09-21 20:15 — replaces `_run_seq_gpu0.sh` after its identity check was OOM-killed at
# 20:02 (systemd Result: oom-kill). Cause: the check loads DINOv3-7B the ws3d way (fp32 model built on the CPU, 27 GB,
# plus the 26.9 GB fp32 state dict, then cast to bf16 on the card), about 55 GB of host RAM at peak, and it was admitted
# at 42 GB available through a 40 G gate while the 7B x V-JEPA2 match held ~40 GB. The V-JEPA2 fit is already stopped
# (user 2026-09-21 ~19:58: seed 0 only), so the card is free.
#   [1] take the memory queue's start lock (the lock `_gated_run.sh` uses), so the next gated job (the V-JEPA2 x ViT-L
#       match, gate 30 G, which would otherwise start the moment this match ends) cannot slip in first; then wait,
#       holding it, until >= 60 GB is available on two readings 45 s apart;
#   [2] identity check on the freshly extracted scene images on GPU 0 (unchanged call; certificate newer than the
#       extraction report and passing, else nothing is captioned: audit F16);
#   [3] start the gemma4 scene lane on GPU 0 and keep the lock until its vLLM server reports HEALTHY (so the next gated
#       job reads "available" after the server has grown into its footprint), then release the lock and wait.
# Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/seq_gpu0.log; FD=$REPO/v2_data/caption_campaign/targeted/fd_atoms
QLOG=$REPO/v2_data/logs/gated_queue.log; LOCK=$REPO/v2_data/.gated_queue.lock
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
NEED=60
export CAPTION_STORE=$FD CAPTION_SAMPLE=$FD/sample.parquet LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
       PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
say(){ echo "[seq-gpu0b $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
q(){ echo "[identity-fd-gpu0b $(date '+%m-%d %H:%M:%S')] $*" >> "$QLOG"; }
passed(){ [ -s "$FD/identity_check.json" ] && [ -s "$FD/extract_report.json" ] && [ "$FD/identity_check.json" -nt "$FD/extract_report.json" ] \
          && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$FD/identity_check.json"; }
avail(){ free -g | awk '/^Mem:/{print $7}'; }
free0(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' '; }
say "=== seq-gpu0b start (replaces seq-gpu0 after the 20:02 OOM kill of its identity check) ==="
[ -s "$FD/extract_report.json" ] || { say "ABORT: no extraction report — the scene images are not extracted"; exit 2; }
exec 9>"$LOCK"
if ! passed; then
  say "[1] taking the memory-queue start lock; then waiting for >= ${NEED} GB available (now $(avail) GB)"
  flock 9; q "LOCK taken by seq-gpu0b (identity check needs ~55 GB; waiting for ${NEED}G)"
  ok=0; w=0
  while [ $ok -lt 2 ]; do
    if [ "$(avail)" -ge $NEED ] && [ "$(free0)" -ge 20000 ]; then ok=$((ok + 1)); else ok=0; fi
    [ $((w % 1800)) -eq 0 ] && echo "[seq-gpu0b $(date '+%m-%d %H:%M:%S')]   [1] holding the lock, waiting: avail $(avail) GB, GPU 0 free $(free0) MiB (${w}s)" >> "$LOG"
    sleep 45; w=$((w + 45))
  done
  say "=== [2] identity check on the fresh scene images, GPU 0 (avail $(avail) GB) ==="; q "START identity (avail $(avail)G)"
  ( cd graph_pipeline && env CUDA_VISIBLE_DEVICES=0 $PY s30_identity_check.py ) >>"$LOG" 2>&1 9>&-; rc=$?
  q "END identity rc=$rc"
  if [ $rc -ne 0 ]; then flock -u 9; say "ABORT: identity check crashed (rc=$rc); lock released"; exit 3; fi
  passed || { flock -u 9; say "ABORT: identity check FAILED or stale — nothing captioned (F16 class): $(tr -d '\n ' < $FD/identity_check.json 2>/dev/null)"; exit 4; }
  say "[2] identity PASS: $(tr -d '\n ' < $FD/identity_check.json)"
else
  say "[2] identity PASS already present — skip"; flock 9; q "LOCK taken by seq-gpu0b (gemma4 server start)"
fi
say "=== [3] gemma4 scene lane on GPU 0 (lock held until its server is HEALTHY) ==="
t0=$(date +%s)
/usr/bin/bash scripts/one_off/_run_gemma4_fd_atoms_5090.sh >>"$LOG" 2>&1 9>&- &
G4=$!
for i in $(seq 1 240); do
  sleep 15
  if [ -f "$FD/.serve_gemma4.out" ] && [ "$(stat -c %Y "$FD/.serve_gemma4.out")" -ge "$t0" ] && /usr/bin/grep -q HEALTHY "$FD/.serve_gemma4.out"; then break; fi
  kill -0 $G4 2>/dev/null || break
done
flock -u 9; exec 9>&-; q "LOCK released by seq-gpu0b (avail $(avail)G)"
say "[3] memory-queue lock released (gemma4 server $(/usr/bin/grep -q HEALTHY "$FD/.serve_gemma4.out" 2>/dev/null && echo HEALTHY || echo 'not healthy yet / lane ended'); avail $(avail) GB)"
wait $G4 && say "gemma4 scene lane rc=0" || say "WARNING: gemma4 scene lane rc!=0"
say "=== SEQ-GPU0B DONE ==="
