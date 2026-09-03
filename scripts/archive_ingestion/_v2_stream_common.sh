#!/bin/bash
# _v2_stream_common.sh — shared machinery for the v2 streaming extractors. SOURCE this, don't run it.
#
# Extends _run_v2_stream_extract.sh (the original 7B streamer) with the one thing it lacks:
# MUTUAL EXCLUSION ON THE GPU. Three independent streamers (7B / AIM / V-JEPA2) would otherwise
# hold the card at the same time — the exact failure mode the repo rule forbids (parallel GPU
# lanes caused CUDA-702/OOM and lying markers; see the "sequential driver over parallel GPU
# lanes" feedback). Every extractor invocation here runs under flock on $V2_GPU_LOCK.
#
# WHY flock RATHER THAN ONE UNIFIED 7B->AIM->vjepa2 DRIVER:
#   - Correct regardless of what is running. The invariant ("at most one extractor on the GPU")
#     is enforced by the kernel at the point of use, not by a loop's control flow. A stray manual
#     extractor invocation that also flocks can never collide either; a unified driver only
#     protects jobs that are inside its own loop.
#   - Per-backbone isolation. Each backbone keeps its own unit, log, drain state and restart.
#     AIM dying on a missing weight file must not stall 7B — the gate-scoring backbone (G1-G7 are
#     7B-scored). In a unified driver, changing or restarting any one backbone restarts all three.
#   - It degrades safely. If a lane is stopped, the others simply take the lock sooner.
#   - Practically fair despite flock(2)'s unspecified wake order: the lock is held ONLY around the
#     extractor pass and is ALWAYS released before the sleep, so a lane that just finished a pass
#     is sleeping ($V2_SLEEP) while its peers contend. No lane can re-grab the lock instantly.
#
# The cost is that the live 7B streamer, which does NOT take the lock, must be cut over to
# _run_v2_stream_7b_locked.sh before the AIM/vjepa2 lanes are started. That is cheap and safe:
# the extractors resume by ".pt exists", so stopping the 7B streamer between passes loses nothing.
#
# Contract for callers: define a shell function `v2_pass` that runs exactly one extractor
# invocation over "${V2_SHARD_ARGS[@]}", then call `v2_stream_loop`.

set -uo pipefail

V2_REPO=/home/jubooz/landscape_signatures
V2_PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
V2_CROPS=$V2_REPO/v2_data/corrected_crops
V2_DRAIN=$V2_REPO/v2_data/PHASE1_DONE.marker
V2_GPU_LOCK=${V2_GPU_LOCK:-$V2_REPO/v2_data/.gpu.lock}
V2_SLEEP=${V2_SLEEP:-600}
# M1 framing = fov90 (STAGING M1: "corrected core @ fov90 (google/pano) + apple corrected").
# The M2 pass is the SAME scripts with V2_FOV=fov72 (STAGING M2: "google/pano swapped to the
# fov72 variants") — see v2_shard_dirs for why apple is M1-only.
V2_FOV=${V2_FOV:-fov90}

# Populate V2_SHARD_ARGS with the --shard-dir allow-list for the current milestone.
# Only directories that actually hold a finalized *.tar are passed (reproject_fix writes
# *.tar.part while a shard is still being filled; the glob deliberately ignores those).
# (V2_NDIRS is the true directory count: V2_SHARD_ARGS holds two entries per dir — the
# --shard-dir flag AND the path — so ${#V2_SHARD_ARGS[@]} double-counts. The live 7B
# streamer's "pass over N dir(s)" line has that off-by-2x; it is log-only, but not repeated here.)
v2_shard_dirs() {
  V2_SHARD_ARGS=(); V2_NDIRS=0
  local d
  for d in "$V2_CROPS/google/$V2_FOV" "$V2_CROPS/mapillary_pano/$V2_FOV"; do
    [ -d "$d" ] && [ -n "$(ls -A "$d"/*.tar 2>/dev/null)" ] && {
      V2_SHARD_ARGS+=(--shard-dir "$d"); V2_NDIRS=$((V2_NDIRS+1)); }
  done
  # Apple emits ONE achievable corrected variant (below-horizon-capped ~58-66 deg) and has no FOV
  # lever at all (D8), so its tars are the SAME bytes under either framing and it is ALWAYS listed.
  #
  # It used to be gated on [ "$V2_FOV" = "fov90" ], on the rationale that the M2/fov72 pass reuses
  # apple's M1 .pt files and re-listing apple "would re-extract 3.5M rows for nothing". BOTH halves
  # of that were wrong:
  #   - It re-extracts NOTHING. --v2 keys a shard <parent-dir>__<basename>, and apple's parent dir
  #     is `fov_capped` under EITHER framing, so the fov72 lane computes the exact same
  #     fov_capped__corrected-apple-* keys the M1 lane already wrote .pt files for. main() filters
  #     `remaining` against `completed` BEFORE it scans any tar, so listing apple costs one
  #     directory glob and zero forwards. (Verified: 0 shards remaining with the M1 .pt present.)
  #   - The reuse only ever held for 7B, the one backbone that runs BOTH lanes into ONE output dir.
  #     AIM and V-JEPA2 are registered to extract ONCE, on the final framing, into their OWN output
  #     dirs (training_data_v2_aim / _vjepa2) — they never run an fov90 lane, so there are no apple
  #     .pt files to reuse. With the gate in place, `V2_FOV=fov72 _run_v2_stream_aim.sh` (the
  #     registered-default framing: "fov72 is production unless G3-M2 fires") extracted google+pano
  #     ONLY and dropped apple — a whole source, ~3.5M rows — from two of the three backbones, then
  #     printed "DRAINED" and exited 0. Silent, and invisible until a downstream join came up short.
  # A lane that legitimately wants apple skipped can set V2_APPLE=0; the default includes it.
  if [ "${V2_APPLE:-1}" = "1" ]; then
    d=$V2_CROPS/apple/fov_capped
    [ -d "$d" ] && [ -n "$(ls -A "$d"/*.tar 2>/dev/null)" ] && {
      V2_SHARD_ARGS+=(--shard-dir "$d"); V2_NDIRS=$((V2_NDIRS+1)); }
  fi
}

# Run one extractor pass under the GPU lock. Blocks (no -w timeout) until the card is free:
# waiting costs nothing, and this lane's work is not going anywhere.
v2_gpu_run() {
  echo "[$V2_TAG] waiting for GPU lock $V2_GPU_LOCK @ $(date -Is)"
  flock "$V2_GPU_LOCK" "$@"
}

# The drain loop from _run_v2_stream_extract.sh: run a pass over whatever tars exist, and exit only
# once Phase 1 is done AND two consecutive passes saw no new tars.
#
# DRAIN IS RC-GATED (it is not in the original streamer, which drains on tar-count alone). The
# extractor returns 1 if ANY shard failed, and every pass RETRIES the failures — a shard with no
# .pt is simply `remaining` again next pass. So rc!=0 on the pass we drain on means those shards
# are permanently unextractable, not transiently unlucky. Draining anyway would print "DRAINED"
# and exit 0, systemd would record success, and a lane missing shards would look complete — the
# lying-marker failure this repo has been bitten by before (a *_DONE marker firing on a lane that
# "FINISHED WITH FAILURES"). Exit nonzero instead and name the ledger to read.
v2_stream_loop() {
  # rc starts at 0 and is NOT merely declared: `local rc` leaves it UNSET, and reading an unset
  # var under `set -u` kills the loop. It stays 0 across a V2_NDIRS==0 pass (nothing ran, so the
  # last pass cannot have failed), which is the only path that reads it without assigning it.
  local before after idle=0 rc=0
  cd "$V2_REPO/scripts/archive_ingestion" || exit 1
  while :; do
    before=$(find "$V2_CROPS" -name '*.tar' 2>/dev/null | wc -l)
    v2_shard_dirs
    if [ "$V2_NDIRS" -gt 0 ]; then
      echo "=== [$V2_TAG] pass over $V2_NDIRS dir(s) ($V2_FOV) @ $(date -Is) ==="
      v2_pass
      rc=$?
      echo "[$V2_TAG] pass rc=$rc @ $(date -Is)"
    else
      echo "[$V2_TAG] no finalized $V2_FOV tars yet @ $(date -Is)"
    fi
    after=$(find "$V2_CROPS" -name '*.tar' 2>/dev/null | wc -l)
    if [ -f "$V2_DRAIN" ] && [ "$before" -eq "$after" ]; then
      idle=$((idle+1))
      if [ $idle -ge 2 ]; then
        if [ "$rc" -ne 0 ]; then
          echo "[$V2_TAG] DRAIN REFUSED — phase1 done and no new tars, but the last pass exited" >&2
          echo "  rc=$rc: shards failed and stayed failed across retries. This lane is INCOMPLETE." >&2
          echo "  Read the failed_shards.txt ledger in the lane's --output-dir before treating" >&2
          echo "  any of it as extracted; .pt.partial files mark row-count reconciliation misses." >&2
          exit 1
        fi
        echo "[$V2_TAG] DRAINED — phase1 done, no new tars, last pass rc=0"; exit 0
      fi
    else idle=0; fi
    sleep "$V2_SLEEP"   # NOTE: outside the lock, always.
  done
}
