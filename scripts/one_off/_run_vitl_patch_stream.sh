#!/usr/bin/bash
# ViT-L (dino.txt) corpus-wide 8x8 region-token stream — v2/patch_stream_prereg.md
# (REGISTERED 2026-09-02 14:30). lint gate -> selftest (CPU) -> bench (arm F, once:
# batch invariance + fp32/bf16 rule + img/s; writes run_manifest.json) -> run.
# 2026-09-02 16:40 amendment (user: "split across cards"): TWO workers, one per GPU, claiming
# shards dynamically (O_EXCL claims; flock-merged index) so they never touch the same stem.
#   W0 = GPU 0 (5090), shared with the exp-screen screener; runs whenever >= NEED_MB free.
#   W1 = GPU 1 (4090), the user's spatial encoder's card (spatial-leg-spike, 12-21 GB,
#        re-allocates between cycles): W1 runs ONLY while that unit is INACTIVE and yields
#        (rc=75) between shards the moment it comes back — we never crowd the user's job.
#        ALLOW_COTENANT=1 in the environment overrides that (batch 8, ~3.5 GB) at the user's risk.
# After both workers finish, a final single sweep on GPU 0 catches anything left. dinotxt env
# (own env; never baukultur_vpr). Launch ONLY through the gated queue:
#   systemd-run --user -p ManagedOOMPreference=avoid --unit vitl-patch-stream \
#     --working-directory=$R /usr/bin/bash scripts/one_off/_gated_run.sh 16 vitl-patch-stream \
#     /usr/bin/bash scripts/one_off/_run_vitl_patch_stream.sh
set -u
R=/home/jubooz/landscape_signatures
S=$R/scripts/archive_ingestion/extract_vitl_patch_stream.py
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
L=$R/v2_data/logs/vitl_patch_stream.log
MF=$R/graph_pipeline/outputs_v2_vitl/run_manifest.json
USER_UNIT=spatial-leg-spike
say() { echo "[vitl-run $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R"
NEED_MB=11000
minfree() {  # min free MiB on GPU $1 over 3 samples / 40 s (co-tenants fluctuate)
  local m=999999 f k
  for k in 1 2 3; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' ')
    [ "${f:-0}" -lt "$m" ] && m=${f:-0}
    [ $k -lt 3 ] && sleep 20
  done
  echo "$m"
}
say "=== lint gate ==="
( "$PY" -m py_compile "$S" && "$PY" -m pyflakes "$S" ) >> "$L" 2>&1
rc=$?; say "lint rc=$rc"; [ $rc -eq 0 ] || { say "ABORT: lint failed"; exit 2; }
say "=== selftest (CPU) ==="
CUDA_VISIBLE_DEVICES= "$PY" "$S" selftest >> "$L" 2>&1
rc=$?; say "selftest rc=$rc"; [ $rc -eq 0 ] || { say "ABORT: selftest failed"; exit 2; }

if [ -f "$MF" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$MF')).get('precision_decision') else 1)"; then
  say "bench already on record ($(python3 -c "import json; print(json.load(open('$MF'))['precision_decision'])")) — skipping arm F re-run"
else
  say "=== bench (arm F; 2048 frames) ==="
  rc=1
  for attempt in $(seq 1 10); do
    m0=$(minfree 0); m1=$(minfree 1)
    if [ "$m0" -ge "$NEED_MB" ]; then G=0; elif [ "$m1" -ge "$NEED_MB" ] && ! systemctl --user -q is-active $USER_UNIT; then G=1; else
      say "bench: no GPU with >= ${NEED_MB} MiB stably free (GPU0 ${m0} / GPU1 ${m1}) — waiting 120 s"; sleep 120; continue; fi
    say "bench attempt $attempt on GPU $G"
    CUDA_VISIBLE_DEVICES=$G "$PY" "$S" bench --n-frames 2048 --batch 32 --workers 6 >> "$L" 2>&1
    rc=$?; say "bench rc=$rc"; [ $rc -eq 0 ] && break; sleep 120
  done
  [ $rc -eq 0 ] || { say "ABORT: bench failed (arm F)"; exit 3; }
fi

worker0() {   # GPU 0: run whenever memory allows; retry on failure
  local fails=0
  while [ $fails -lt 30 ]; do
    m=$(minfree 0)
    if [ "$m" -lt "$NEED_MB" ]; then say "W0: GPU 0 min free ${m} MiB < ${NEED_MB} — waiting 180 s"; sleep 180; continue; fi
    say "=== W0 run on GPU 0 (free ${m} MiB) ==="
    CUDA_VISIBLE_DEVICES=0 "$PY" "$S" run --batch 32 --workers 6 --worker-tag W0 >> "$L" 2>&1
    rc=$?; say "W0 run rc=$rc"
    case $rc in 0|76) return 0;; esac
    fails=$((fails+1)); sleep 180
  done
  say "W0: gave up after 30 failures"; return 1
}
worker1() {   # GPU 1: only while the user's spatial encoder unit is inactive (unless ALLOW_COTENANT=1)
  local fails=0 batch=32 need=$NEED_MB
  while [ $fails -lt 30 ]; do
    if systemctl --user -q is-active $USER_UNIT; then
      if [ "${ALLOW_COTENANT:-0}" = "1" ]; then batch=8; need=4500; else sleep 300; continue; fi
    else batch=32; need=$NEED_MB; fi
    m=$(minfree 1)
    if [ "$m" -lt "$need" ]; then say "W1: GPU 1 min free ${m} MiB < ${need} — waiting 180 s"; sleep 180; continue; fi
    say "=== W1 run on GPU 1 (free ${m} MiB, batch $batch, $USER_UNIT $(systemctl --user is-active $USER_UNIT)) ==="
    if [ "${ALLOW_COTENANT:-0}" = "1" ]; then Y=(); else Y=(--yield-to-unit $USER_UNIT); fi
    CUDA_VISIBLE_DEVICES=1 "$PY" "$S" run --batch $batch --workers 6 --worker-tag W1 "${Y[@]}" >> "$L" 2>&1
    rc=$?; say "W1 run rc=$rc"
    case $rc in 0|76) return 0;; 75) sleep 300; continue;; esac
    fails=$((fails+1)); sleep 180
  done
  say "W1: gave up after 30 failures"; return 1
}
say "=== two workers: W0 (GPU 0) + W1 (GPU 1, yields to $USER_UNIT) ==="
worker0 & P0=$!
sleep 90       # let W0 claim its first shard and load the model before W1 starts
worker1 & P1=$!
wait $P0; wait $P1
say "=== final sweep (single worker, GPU 0) ==="
for attempt in $(seq 1 10); do
  m=$(minfree 0); [ "$m" -ge "$NEED_MB" ] || { sleep 180; continue; }
  CUDA_VISIBLE_DEVICES=0 "$PY" "$S" run --batch 32 --workers 6 --worker-tag SWEEP >> "$L" 2>&1
  rc=$?; say "sweep rc=$rc"; [ $rc -eq 0 ] && { say "=== ALL DONE ==="; exit 0; }
  sleep 180
done
say "ABORT: final sweep never completed"; exit 4
