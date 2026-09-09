#!/usr/bin/env bash
# Region <-> term scoring (prereg v2/region_term_scoring_prereg.md, REGISTERED 2026-09-02 19:20 +
# Amendment 1). battery -> vocab -> channel-a (CPU) -> channel-b (GPU: text tower + per-region top-3)
# -> agree. dinotxt env. PREREQ: reg-1 + reg-2 markers, bridge marker. Gate 40G.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s37_region_terms.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# reg.-2 Amendment 3: the primary config is the 20-epoch refit once its directory exists
for _t in e40 e20; do [ -z "${S36_TAG:-}" ] && [ -f "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_${_t}/score_meta.json" ] && export S36_TAG=$_t; done; export S36_TAG="${S36_TAG:-}"
say(){ echo "[s37-run $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_pick(){ [ -f /home/jubooz/landscape_signatures/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -ge 8000 ] && { echo $g; return; }; done; echo ""; }
for m in outputs_v2_vitl/PATCH_STREAM_CERTIFIED.marker outputs_v2_vitl/region_axes/REGION_AXES_DONE.marker outputs_v2_vitl/region_sae/REGION_SAE_DONE.marker outputs_v2_7b/dinotxt_bridge/DINOTXT_BRIDGE_CERTIFIED.marker; do
  [ -f "$m" ] || { say "ABORT: $m missing"; exit 2; }; done
G=$(gpu_pick); say "battery + channel-a on GPU '${G:-cpu}' (2026-09-06: channel A's maxT null runs as one GEMM per condition on the device)"
say "primary config tag '${S36_TAG:-<none>}' (Amendment 3); channel B = Amendment 2 (centered, hub-corrected, maxT bar)"
say "=== battery ==="; CUDA_VISIBLE_DEVICES=$G $PY s37_region_terms.py battery >>"$LOG" 2>&1 || { say "ABORT: battery FAIL"; exit 2; }
say "=== vocab ===";   CUDA_VISIBLE_DEVICES= $PY s37_region_terms.py vocab   >>"$LOG" 2>&1 || { say "ABORT: vocab"; exit 3; }
say "=== channel-a ==="; CUDA_VISIBLE_DEVICES=$G $PY s37_region_terms.py channel-a >>"$LOG" 2>&1 || { say "ABORT: channel-a"; exit 4; }
for attempt in $(seq 1 20); do
  G=$(gpu_pick); [ -n "$G" ] || { say "channel-b: no GPU with >= 8 GB free — waiting 300 s"; sleep 300; continue; }
  say "=== channel-b on GPU $G (attempt $attempt) ==="
  CUDA_VISIBLE_DEVICES=$G $PY s37_region_terms.py channel-b --device cuda --regions >>"$LOG" 2>&1; rc=$?; say "channel-b rc=$rc"
  [ $rc -eq 0 ] && break; sleep 300
done
[ $rc -eq 0 ] || { say "ABORT: channel-b never completed"; exit 5; }
say "=== agree ==="; CUDA_VISIBLE_DEVICES= $PY s37_region_terms.py agree >>"$LOG" 2>&1 || { say "ABORT: agree"; exit 6; }
say "=== ALL DONE ==="; tail -2 "$LOG"
