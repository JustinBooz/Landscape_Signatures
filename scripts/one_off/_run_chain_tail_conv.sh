#!/usr/bin/env bash
# Tail of the CONVERGED region-dictionary chain + the native-seed lane, on the first card that frees
# (user 2026-09-18: "Finish the region dictionary chain and seed lane"). Nothing here is new work: it
# relaunches the two registered drivers, in order, without editing either.
#   [1] s37 region terms (reg. 3, tag `conv`) — the last stage of the chain, aborted 2026-09-18 14:14
#       at channel-a on a corrupt per-shard code archive (`native__corrected-flickrcore-000015.codes.npz`,
#       Bad CRC-32). That archive was re-scored and verified 2026-09-18 23:36; channel A needs ~8 GB on a
#       card for its permutation GEMMs, so this waits for one instead of falling back to the CPU form.
#   [2] the native-seed lane (`_run_native_seeds.sh`) — the fit-sample native pass is re-run because the
#       certification gates were corrected (G1 excludes frames whose tar member was absent and so carry no
#       pixels; G3 gates the EXACT identity, `contributions_region_norm`, not the home-token-only pooling,
#       which the battery measures at p99 0.27 and is not what the decomposition claims). Per-shard
#       `.native.rows.json` completion markers are removed so every shard recomputes in place.
# The caption lanes keep their cards: this only ever starts when one has real headroom. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/chain_tail_conv.log
# CUDA enumerates by speed unless told otherwise, and on this box that is NOT nvidia-smi's order: the card
# this script picks by nvidia-smi index must be addressed in the same order, or CUDA_VISIBLE_DEVICES=0 lands
# on the 4090 that holds the molmo2 server (OOM at 2026-09-19 11:39). Every other driver here sets this.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
FIT=/media/jubooz/EXTERNAL_3/v2_native_seeds/fit
say(){ echo "[chain-tail $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_gpu(){ local need=$1 w=0 g f
  while :; do
    for g in 0 1; do f=$(free_mib "$g"); [ "${f:-0}" -ge "$need" ] && { echo "$g"; return 0; }; done
    [ $((w % 1800)) -eq 0 ] && echo "[chain-tail $(date '+%m-%d %H:%M:%S')]   waiting for a card with >= ${need} MiB free (0:$(free_mib 0) 1:$(free_mib 1)) (${w}s)" >> "$LOG"
    sleep 30; w=$((w + 30))          # 30 s, not 300: the moment a caption lane ends, this chain takes the card
                                     # (user 2026-09-18 "Finish the region dictionary chain and seed lane"); the
                                     # scene backfill's own waiter needs 22 GB and yields to a card in use
  done; }
# ---- [1] s37 region terms on the converged codes -------------------------------------------------------
# done = channel B's meta already names the CONVERGED config (the 2026-09-11 marker is the e40 run's)
RT=$REPO/graph_pipeline/outputs_v2_vitl/region_terms
conv_done(){ python3 -c "import json,sys
try: sys.exit(0 if json.load(open('$RT/channel_b_meta.json')).get('config','').endswith('_s0_conv') else 1)
except Exception: sys.exit(1)"; }
if ! conv_done; then
  G=$(wait_gpu 9000); say "=== [1] s37 region terms (conv): card $G has $(free_mib "$G") MiB free ==="
  env S36_TAG=conv /usr/bin/bash scripts/one_off/_gated_run.sh 40 s37-region-terms-conv \
      /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh >>"$LOG" 2>&1
  rc=$?; say "s37 region terms rc=$rc"
  [ $rc -eq 0 ] || say "WARNING: s37 region terms rc=$rc — see v2_data/logs/s37_region_terms.log"
else
  say "=== [1] s37 region terms already marked done — skip ==="
fi
# ---- [2] native-seed lane ------------------------------------------------------------------------------
if [ ! -f "$REPO/graph_pipeline/outputs_v2_vitl/native_seeds/NATIVE_SEEDS_FIT_CERTIFIED.marker" ]; then
  n=$(ls "$FIT"/*.native.rows.json 2>/dev/null | wc -l)
  if [ "$n" -gt 0 ]; then
    say "=== [2] clearing $n stale per-shard completion markers (the seeds/labels/contrib are overwritten in place) ==="
    rm -f "$FIT"/*.native.rows.json
  fi
  # smoke: two small shards first — one that holds a frame without pixels (G1 min was 0.0 there) and one clean —
  # so a wrong statistic is caught in two minutes instead of after the ~7 GPU-hour pass. Their outputs are kept:
  # the full pass skips a shard whose rows.json exists, so nothing is computed twice.
  SMOKE_A=native_corrected__expansion-mapillary_expansion-000006; SMOKE_B=native__corrected-flickrcore-000016
  if [ ! -f "$FIT/$SMOKE_A.native.rows.json" ]; then
    G=$(wait_gpu 14000); say "=== [2a] smoke pass on two shards (GPU $G, $(free_mib "$G") MiB free) ==="
    ( cd "$REPO/graph_pipeline" && CUDA_VISIBLE_DEVICES=$G /home/jubooz/anaconda3/envs/dinotxt/bin/python \
        s40_native_seeds.py fit-sample --stems "$SMOKE_A" "$SMOKE_B" ) >>"$LOG" 2>&1 || { say "ABORT: smoke pass"; exit 3; }
    python3 - "$FIT/$SMOKE_A.native.rows.json" "$FIT/$SMOKE_B.native.rows.json" >>"$LOG" 2>&1 <<'PY'
import json, sys
bad = 0
for p in sys.argv[1:]:
    r = json.load(open(p))
    print(f"[smoke] {r['stem']}: frames {r['n_frames']}/{r.get('n_frames_in_shard')} "
          f"(without pixels {r.get('frames_without_pixels')}), cos_min {r.get('cos_pooled_vs_sidecar_min')}, "
          f"identity_dev_p99 {r.get('identity_dev_p99')}, home_norm_dev_p99 {r.get('home_norm_dev_p99')}, "
          f"seeds/frame {r.get('seeds_per_frame_median')}", flush=True)
    if (r.get('cos_pooled_vs_sidecar_min') or 0) < 0.995 or (r.get('identity_dev_p99') or 1) > 1e-2:
        bad = 1
sys.exit(bad)
PY
    if [ $? -ne 0 ]; then say "ABORT: the smoke shards still miss G1 or G3 — the full pass is NOT started"; exit 3; fi
    say "smoke pass OK"
  fi
  say "=== [2] native-seed lane (fit-sample native pass → certify) ==="
  /usr/bin/bash scripts/one_off/_run_native_seeds.sh >>"$LOG" 2>&1; say "native-seed lane rc=$?"
else
  say "=== [2] native seeds already certified — skip ==="
fi
say "=== CHAIN TAIL DONE ==="
