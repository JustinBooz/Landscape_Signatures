#!/bin/bash
# _run_v2_stream_7b_locked.sh — lock-aware successor to _run_v2_stream_extract.sh.
#
# IDENTICAL extractor invocation to the live streamer (same flags, same workers, same batch,
# same drain logic — verified against _run_v2_stream_extract.sh). The ONLY change: the pass runs
# under flock on the shared GPU lock, so 7B, AIM and V-JEPA2 can stream concurrently as units
# without ever holding the card at the same time.
#
# Cut over to this the moment a second streamer is started — the original takes NO lock, so it
# would collide with anything else. Cutting over is free: the extractor resumes by ".pt exists",
# so stopping the old unit between passes loses at most the in-flight tar (whose per-shard save
# only happens on full tar consumption anyway — D16).
#
# 7B is the GATE-SCORING backbone (G1-G7 stay 7B-scored) and the bulk of the GPU budget
# (~13.5 of the ~17-18 GPU-days).
#
# 7B — and ONLY 7B — needs BOTH framings: fov90 is M1 (~6.7 GPU-days, where ALL GATES SCORE) and
# fov72 is M2, the FOV-standardization lever (~3.4 GPU-days, "Arm 2 = only the dual-FOV 7B pass").
# So the registration-safe way to fill idle GPU right now is a SECOND lane of this same script
# with V2_FOV=fov72 — not the AIM/vjepa2 lanes, which are registered to extract ONCE on the final
# framing and would be betting on a verdict that has not been scored (see their guards).
# The fov72 tars are already landing (--fov-mode both is reproject_fix's default), and the .pt
# stems cannot collide: --v2 keys shards <parent-dir>__<basename>, so fov90__corrected-google-000
# and fov72__corrected-google-000 are distinct rows in the same output dir.
#
#   V2_FOV=fov90  -> M1 (default)          V2_FOV=fov72 -> M2 / Arm 2

set -uo pipefail
source /home/jubooz/landscape_signatures/scripts/archive_ingestion/_v2_stream_common.sh

V2_TAG=7b-$V2_FOV

v2_pass() {
  v2_gpu_run env EXTRACT_NUM_WORKERS=4 \
      "$V2_PY" extract_7b_embeddings.py --v2 "${V2_SHARD_ARGS[@]}" \
      --output-dir "$V2_REPO/training_data_v2_7b" --compile --batch-size 48
}

v2_stream_loop
