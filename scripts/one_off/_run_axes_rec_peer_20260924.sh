#!/usr/bin/env bash
# After the full-reconstruction control's axes chain finishes: the same peer prediction (native CLS → the control's K64 scores), so the
# arm's recoverability (RESULTS §3m) is compared against a control in the same reconstruction space.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
OUT=$REPO/graph_pipeline/outputs_v2_vitl_rec/explanatory_axes_20260924; L=$REPO/v2_data/logs/axes_vitl_rec_v2.log
say(){ echo "[axes-rec-peer $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
until /usr/bin/grep -q "DONE — explanatory axes on vitl_rec_v2" "$L" 2>/dev/null; do systemctl --user is-active --quiet axes-vitl_rec_v2 || { [ -f "$OUT/scales_k64.done.json" ] && break; say "ABORT: rec chain ended early"; exit 2; }; sleep 120; done
say "stage peer (rec ← native CLS)"; CUDA_VISIBLE_DEVICES= bash scripts/one_off/_run_dino_explanatory_axes.sh peer --variant vitl_rec_v2 --out "$OUT" --peer vitl_v2 --rank 64 >>"$L" 2>&1; say "rc=$? peer"
