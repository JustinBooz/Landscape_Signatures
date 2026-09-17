#!/usr/bin/env bash
# Native-decomposition seeds → SAM 3 masks → masked crops (v2/native_decomposition_seeds_prereg.md, stages 0–6).
# Gates, in order, each checked here and again inside the instruments:
#   the three COOLED markers of the region dictionary; PATCH_STREAM_CERTIFIED; the batteries (s40, s40b);
#   then tau → fit-sample native pass (GPU, ≈ 1–2 h) → certify (G1–G4) → SAM 3 pilot (2,000 frames) → stage-A select → masks → masked crops.
# STOPS before the caption lanes (they are launched separately after the square-crop lanes close — the registered
# baseline) and NEVER runs the corpus pass (stage 8: only on the user's go). Resumable per stage. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
PYD=/home/jubooz/anaconda3/envs/dinotxt/bin/python; PYV=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/native_seeds.log; export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
say(){ echo "[native-seeds $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ say "ABORT: $1"; exit 1; }
B=outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64; NS=outputs_v2_vitl/native_seeds; BAT=outputs_synthetic/native_seeds_battery
until [ -f "${B}_s0_conv/COOLED" ] && [ -f "${B}_s1_conv/COOLED" ] && [ -f "${B}_s2_conv/COOLED" ]; do say "waiting for the three COOLED markers"; sleep 900; done
say "dictionary cooled: $(for s in 0 1 2; do echo -n "s$s@e$(cat ${B}_s${s}_conv/COOLED) "; done)"
gpu_pick(){ best=""; bf=0; for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -gt "$bf" ] && { bf=$f; best=$g; }; done; [ "$bf" -ge "${1:-12000}" ] && echo $best || echo ""; }
wait_gpu(){ local need=$1; while :; do G=$(gpu_pick "$need"); [ -n "$G" ] && { echo "$G"; return; }; sleep 300; done; }
# [0] batteries
[ -f "$BAT/NATIVE_SEEDS_BATTERY_CERTIFIED.marker" ] || { say "=== s40 battery ==="; CUDA_VISIBLE_DEVICES= $PYD s40_native_seeds.py battery >>"$LOG" 2>&1 || die "s40 battery FAIL"; }
if [ ! -f "$BAT/SAM3_INTERFACE_CERTIFIED.marker" ]; then G=$(wait_gpu 12000); say "=== SAM 3 interface battery on GPU $G ==="; CUDA_VISIBLE_DEVICES=$G $PYV s40b_sam3_masks.py battery --device cuda --n 20 >>"$LOG" 2>&1 || die "SAM 3 battery FAIL"; fi
# [1] tau
[ -f "$NS/tau.parquet" ] || { say "=== tau ==="; CUDA_VISIBLE_DEVICES= $PYD s40_native_seeds.py tau >>"$LOG" 2>&1 || die "tau"; }
# [2] fit-sample native pass (GPU)
if [ ! -f "$NS/NATIVE_SEEDS_FIT_CERTIFIED.marker" ]; then
  G=$(wait_gpu 14000); say "=== fit-sample native pass on GPU $G ==="; CUDA_VISIBLE_DEVICES=$G $PYD s40_native_seeds.py fit-sample >>"$LOG" 2>&1 || die "fit-sample pass"
  say "=== certify ==="; CUDA_VISIBLE_DEVICES= $PYD s40_native_seeds.py certify >>"$LOG" 2>&1 || die "certification FAIL (G1–G4) — nothing SAM or corpus runs"
fi
# ---- caption backfill first (user 2026-09-17 14:35 "don't the caption backfills on the converged dictionaries need to finish first?"):
# the SAM stages (GPU-heavy) wait for the square-crop caption lanes on the CONVERGED core to close — the registered baseline —
# so the caption backfill keeps the cards; stages 0–3 above are cheap (≈ 1 GPU h) and only certify the seeds.
SQ=$REPO/v2_data/caption_campaign/targeted/region_crops
until [ -f "$SQ/TARGETED_CAPTIONS_DONE.marker" ] && [ -f "$SQ/terms/REGION_CROP_TERMS_DONE.marker" ] && [ -f "$SQ/conv_selection.marker" ]; do say "waiting for the square-crop caption lanes on the converged core (baseline)"; sleep 900; done
# [4] SAM 3 pilot
[ -f "$NS/pilot_report.json" ] || { G=$(wait_gpu 12000); say "=== SAM 3 pilot on GPU $G ==="; CUDA_VISIBLE_DEVICES=$G $PYV s40b_sam3_masks.py pilot --device cuda --n 2000 >>"$LOG" 2>&1 || die "pilot"; say "pilot: $(cat $NS/pilot_report.json | tr -d '\n ')"; }
# [5] stage A
[ -f "$NS/stageA_selection.parquet" ] || { say "=== stage-A select ==="; CUDA_VISIBLE_DEVICES= $PYV s40b_sam3_masks.py select >>"$LOG" 2>&1 || die "select"; }
if [ ! -f "/media/jubooz/DISK_1/v2_native_seeds/masks_stageA/masks.parquet" ] || ! $PY -c "import pandas as pd,sys; m=pd.read_parquet('/media/jubooz/DISK_1/v2_native_seeds/masks_stageA/masks.parquet'); s=pd.read_parquet('$NS/stageA_selection.parquet'); sys.exit(0 if m.seed_id.nunique() >= s.seed_id.nunique() else 1)"; then
  G=$(wait_gpu 12000); say "=== stage-A masks on GPU $G ==="; CUDA_VISIBLE_DEVICES=$G $PYV s40b_sam3_masks.py run --device cuda >>"$LOG" 2>&1 || die "stage-A masks"; fi
# [6] masked crops (CPU)
[ -f "/media/jubooz/DISK_1/v2_caption_stores/region_segments/crop_check.json" ] || { say "=== masked crops ==="; CUDA_VISIBLE_DEVICES= $PYD s40c_masked_crops.py build >>"$LOG" 2>&1 || die "masked crops"; }
say "=== STAGES 0–6 DONE — caption lanes on region_segments run after the square-crop lanes close; the corpus pass only on the user's go ==="
