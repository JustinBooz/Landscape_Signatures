#!/usr/bin/bash
# Post-sweep driver for the patch chain (armed 2026-09-04 13:00). Idles until the ViT-L sweep logs
# "=== ALL DONE ===" and no vitl-patch* unit is active, then runs the registered order, each step
# through the memory-gated queue as its own unit, waiting for each to END in gated_queue.log:
#   1 certify-1   arms F,A2,B,D,E,C4 (dinotxt env; GPU picker; gate 30G)  -> marker needs A1 too
#   2 7b-sample-g0/g1  7B fit-sample 8x8 pass on BOTH GPUs (2:1 static split) + final sweep
#   3 certify-2   arms A1,C8 + report -> PATCH_STREAM_CERTIFIED.marker (gate 30G)
#   4 s35         region axes (gate 60G)      5 s36 region SAEs (gate 40G, GPU)
#   6 s37         region terms (gate 40G)     — each refuses without its predecessor's marker.
set -u
cd /home/jubooz/landscape_signatures
L=v2_data/logs/post_sweep.log; SL=v2_data/logs/vitl_patch_stream.log; Q=v2_data/logs/gated_queue.log
say(){ echo "[post-sweep $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
gated(){ # gated <need_gb> <unit> <cmd...>: launch through the gate and wait for END
  local need=$1 name=$2; shift 2
  systemd-run --user -p ManagedOOMPreference=avoid --unit "$name" --working-directory=/home/jubooz/landscape_signatures \
    /usr/bin/bash scripts/one_off/_gated_run.sh "$need" "$name" "$@" >>"$L" 2>&1
  say "launched $name (gate ${need}G)"
  until /usr/bin/grep -q "^\[$name .*\] END rc=" "$Q"; do sleep 60; done
  rc=$(/usr/bin/grep "^\[$name .*\] END rc=" "$Q" | tail -1 | sed 's/.*rc=//'); say "$name END rc=$rc"; return "$rc"
}
say "armed; waiting for the sweep"
until /usr/bin/grep -q "=== ALL DONE ===" "$SL" && ! systemctl --user -q is-active vitl-patch-stream vitl-patch-W2 2>/dev/null; do sleep 120; done
say "=== sweep done; post-sweep chain starts ==="
gated 30 certify-1 /usr/bin/bash scripts/one_off/_run_certify_patch_stream.sh F,A2,B,D,E,C4 || say "WARNING: certify-1 rc!=0 (continuing; A1 pending)"
# 7B pass on BOTH cards (user 2026-09-04): static 2:1 split, lock-safe shared index; wait for both
systemd-run --user -p ManagedOOMPreference=avoid --unit 7b-sample-g0 --working-directory=/home/jubooz/landscape_signatures \
  /usr/bin/bash scripts/one_off/_gated_run.sh 45 7b-sample-g0 /usr/bin/bash scripts/one_off/_run_7b_patch_sample.sh 0 "0,1/3" 16 >>"$L" 2>&1
systemd-run --user -p ManagedOOMPreference=avoid --unit 7b-sample-g1 --working-directory=/home/jubooz/landscape_signatures \
  /usr/bin/bash scripts/one_off/_gated_run.sh 45 7b-sample-g1 /usr/bin/bash scripts/one_off/_run_7b_patch_sample.sh 1 "2/3" 8 >>"$L" 2>&1
say "launched 7b-sample-g0 (GPU 0, parts 0,1/3) + 7b-sample-g1 (GPU 1, part 2/3)"
for u in 7b-sample-g0 7b-sample-g1; do until /usr/bin/grep -q "^\[$u .*\] END rc=" "$Q"; do sleep 60; done; say "$u END rc=$(/usr/bin/grep "^\[$u .*\] END rc=" "$Q" | tail -1 | sed 's/.*rc=//')"; done
# a final single pass on GPU 0 catches anything a failed worker left (resumable by index)
gated 45 7b-sample-final /usr/bin/bash scripts/one_off/_run_7b_patch_sample.sh 0 "" 16 || { say "ABORT: 7B sample pass failed"; exit 2; }
gated 30 certify-2 /usr/bin/bash scripts/one_off/_run_certify_patch_stream.sh A1,C8 || { say "ABORT: certify-2 failed"; exit 3; }
[ -f graph_pipeline/outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker ] || { say "STOP: no PATCH_STREAM_CERTIFIED.marker after all arms — read the report"; exit 4; }
say "PATCH_STREAM_CERTIFIED.marker present"
gated 60 s35-region-axes /usr/bin/bash scripts/one_off/_run_s35_region_axes.sh || { say "ABORT: s35"; exit 5; }
gated 40 s36-region-sae /usr/bin/bash scripts/one_off/_run_s36_region_sae.sh || { say "ABORT: s36"; exit 6; }
gated 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh || { say "ABORT: s37"; exit 7; }
say "=== POST-SWEEP CHAIN DONE ==="
