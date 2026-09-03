#!/bin/bash
# _run_v2_stream_aim.sh — stream AIM-7B extraction behind Phase 1, one GPU job at a time.
#
# AIM-7B is the v2 THIRD backbone (D17), replacing vith16plus. Registered protocol, all of it
# load-bearing — do not "tidy" these flags:
#   --v2                 D16 provenance: refuses dataset-* tars + canonical v1 output dirs,
#                        keys shards <parent-dir>__<basename> (the fov90/fov72 tars share
#                        basenames), enforces tar-vs-.pt row-count reconciliation.
#   --pooling mean       AIM has NO CLS token. The checkpoint's 'attentive' head is
#                        ImageNet-1k LABEL-trained and is barred from study fields (diagnostic
#                        only) — passing it here would import label supervision into a
#                        frozen-SSL extraction.
#   --pool-blocks 14-19  the checkpoint's own LAYERS_BEST probe set (registered readout).
#   --stop-at-block 19   = max(14..19), so blocks 20-31 are never computed. 104.9 vs 66.1 img/s
#                        (1.52 vs 2.41 GPU-days @13.8M) for a BIT-IDENTICAL readout.
#   --dtype bf16         bf16 weights + the REQUIRED SinCos patch. Unpatched bf16 cannot run at
#                        all; cos 0.999982 vs fp32, 12.97 GB. (f32-autocast is supported but its
#                        26.54 GB of weights do not fit the pinned batch.)
#   --expect-dim 4096    width was READ from the checkpoint 2026-07-15 and pinned in
#                        config.py::aim_v2 — assert it rather than discover a silent drift.
# Input is 224 NATIVE (patch-14 -> 256 tokens): the extractor resizes the same corrected 518 crop
# every backbone reads. Framing is identical study-wide; only the model's input resize differs.
#
# AIM_BATCH is in PAIRS (x2 images): the default 32 IS the pinned B=64 bench point (17.62 GB peak;
# B=128 buys +1.2% for +4 GB, B=256 OOMs) — left unset on purpose.
# Compile stays OFF by measured decision (the forward is ~9x faster than decode can feed it, so a
# compiled forward buys nothing real while risking silent per-shape recompiles).
# AIM's GPU path is so cheap that extraction is DATA-LOADING bound, so decode workers — not batch
# size — realize the bench rate. Capped below the extractor's default 12 because Phase 1's re-crop
# is saturating CPU/network right now; raise it via the env once the campaign's download lanes are
# done (see the "concurrent lane oversubscription" rule).

set -uo pipefail

# ---------------------------------------------------------------------------------------------
# REGISTRATION GUARD — read before launching this lane.
# STAGING's ladder header registers: "all scored on the 7B backbone; AIM-7B + vjepa2 extract ONCE,
# ON THE FINAL FRAMING". The final framing is NOT known yet — it is the G3-M2 / production-framing
# verdict (PREREGISTRATION G3): fov72 is production UNLESS G3-M2 finds an fov72-induced artifact,
# whose registered action is "adopt fov90 as the production framing and log the amendment".
# So there is no defensible default here, and guessing costs ~1.5 GPU-days of AIM (and ~2.4 of
# vjepa2) plus a re-extraction. Refuse to start rather than silently bet on a framing.
# Once the verdict is in: V2_FOV=fov72 (or fov90) systemd-run ... _run_v2_stream_aim.sh
# ---------------------------------------------------------------------------------------------
if [ -z "${V2_FOV:-}" ]; then
  echo "REFUSING to start: V2_FOV is unset." >&2
  echo "  AIM is registered to extract ONCE, on the FINAL framing (STAGING ladder header)." >&2
  echo "  The final framing is the G3-M2 / production-framing verdict (PREREGISTRATION G3):" >&2
  echo "  fov72 is production unless G3-M2 fires, whose registered action adopts fov90." >&2
  echo "  Set V2_FOV=fov72 or V2_FOV=fov90 explicitly, AFTER that verdict." >&2
  exit 2
fi

source /home/jubooz/landscape_signatures/scripts/archive_ingestion/_v2_stream_common.sh

V2_TAG=aim-$V2_FOV

v2_pass() {
  v2_gpu_run env AIM_WORKERS="${AIM_WORKERS:-8}" \
      "$V2_PY" extract_aim_embeddings.py --v2 "${V2_SHARD_ARGS[@]}" \
      --output-dir "$V2_REPO/training_data_v2_aim" \
      --pooling mean --pool-blocks 14-19 --stop-at-block 19 \
      --dtype bf16 --expect-dim 4096
}

v2_stream_loop
