#!/bin/bash
# _run_v2_stream_vjepa2.sh — stream V-JEPA2 extraction behind Phase 1, one GPU job at a time.
#
# V-JEPA2 (masked-latent, 1664-D) is the v2 backbone that carries the representation-general claim
# together with 7B (AIM is a registered one-directional falsifier, not a quality peer — D17).
#
#   --v2  D16 provenance: refuses dataset-* tars + canonical v1 output dirs, keys shards
#         <parent-dir>__<basename> (fov90/fov72 share basenames), enforces tar-vs-.pt
#         row-count reconciliation.
#
# The extractor has no dtype/resolution flags to pass: its native image path is the only path it
# runs (patch_embed_img + img_mod_embed at 384, NOT the 18-frame video protocol), and the fp32
# weights + autocast-bf16 policy is compiled into it — RoPE upcasts q/k, so a manually-bf16 model
# mismatches v in SDPA. Batch/workers/compile are env-tunable (VJEPA_BATCH=64 pairs,
# VJEPA_COMPILE=1 by default — the giant is compute-bound, so compile is worth it here, unlike
# AIM). The defaults are the benched ones; VJEPA_WORKERS is already capped at 12 upstream to share
# CPU with a heavy chain, which is exactly the situation during Phase 1.

set -uo pipefail

# ---------------------------------------------------------------------------------------------
# REGISTRATION GUARD — identical in force to the AIM lane's; see _run_v2_stream_aim.sh for the
# full reasoning. STAGING: "AIM-7B + vjepa2 extract ONCE, ON THE FINAL FRAMING"; the final framing
# is the G3-M2 verdict. Guessing wrong costs ~2.4 GPU-days here plus a re-extraction.
# ---------------------------------------------------------------------------------------------
if [ -z "${V2_FOV:-}" ]; then
  echo "REFUSING to start: V2_FOV is unset." >&2
  echo "  V-JEPA2 is registered to extract ONCE, on the FINAL framing (STAGING ladder header)." >&2
  echo "  Set V2_FOV=fov72 or V2_FOV=fov90 explicitly, AFTER the G3-M2 framing verdict." >&2
  exit 2
fi

source /home/jubooz/landscape_signatures/scripts/archive_ingestion/_v2_stream_common.sh

V2_TAG=vjepa2-$V2_FOV

v2_pass() {
  v2_gpu_run "$V2_PY" extract_vjepa2_embeddings.py --v2 "${V2_SHARD_ARGS[@]}" \
      --output-dir "$V2_REPO/training_data_v2_vjepa2"
}

v2_stream_loop
