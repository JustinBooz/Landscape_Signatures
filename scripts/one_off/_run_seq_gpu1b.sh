#!/usr/bin/env bash
# GPU 1 (4090) sequencer, 2026-09-21 20:00 — replaces `_run_seq_gpu1.sh` after two user rulings of 2026-09-21 ~19:58
# ("yes" to: seed 0 only for the AIM and V-JEPA2 scene dictionaries; drop the square crops). Differences:
#   * the AIM unit (`sae-scene-conv-aim`, SEEDS "0 1 2") is STOPPED as soon as seed 0 is COOLED. The driver writes
#     seed 0's corpus codes inside its cooldown-2 call and only then writes the COOLED file, so COOLED ⇒ codes on disk;
#     seeds 1 and 2 are not continued (their checkpoints stay at epoch 5);
#   * the square-crop steps are gone: no molmo2 remainder, no s37c terms, no s37d precision (DECISIONS 2026-09-21;
#     the captions already made stay on disk; terms/HOLD_S37C_TERMS stays);
#   * [3b] stays removed (atom-seeded SAM; DECISIONS 2026-09-21 15:32 / 17:51).
# Order, strictly one after another on this card:
#   [1] wait for AIM seed 0 COOLED, then stop the AIM unit (or accept it already inactive)
#   [2] wait until GPU 1 has >= 22 GB free and no compute process (the attention lane's MoGe-3 runs may hold it briefly)
#   [3] confirm the scene extraction is complete (done 2026-09-21 17:04)
#   [4] the scene backfill driver (identity re-check -> molmo2 -> gemma4 skipped once the 5090 lane has it -> lineage
#       terms -> montages -> s47 region profiles)
# Never edit while running; restart-safe (every stage is skipped or resumed by its own markers).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/seq_gpu1.log
FD=$REPO/v2_data/caption_campaign/targeted/fd_atoms
AIM_COOLED=$REPO/graph_pipeline/outputs_v2_aim/interrogation/sae_native4096conv_m32768_k64_COOLED
AIM_CODES=$REPO/graph_pipeline/outputs_v2_aim/interrogation/sae_native4096conv_m32768_k64_codes.npz
AIM_LOG=$REPO/v2_data/logs/sae_scene_conv_aim_v2.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID
say(){ echo "[seq-gpu1b $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free1(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 | tr -d ' '; }
apps1(){ nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader 2>/dev/null | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 1 | tr -d ' ')"; }
say "=== seq-gpu1b start (replaces seq-gpu1: AIM seed 0 only; square crops dropped) ==="
w=0
while [ ! -s "$AIM_COOLED" ] && systemctl --user is-active --quiet sae-scene-conv-aim; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu1b $(date '+%m-%d %H:%M:%S')]   [1] waiting for AIM seed 0 COOLED ($(tail -1 "$AIM_LOG" | cut -c1-120)) (${w}s)" >> "$LOG"
  sleep 30; w=$((w + 30))
done
if [ -s "$AIM_COOLED" ]; then
  if systemctl --user is-active --quiet sae-scene-conv-aim; then
    systemctl --user stop sae-scene-conv-aim
    echo "[sae-conv aim_v2 $(date '+%m-%d %H:%M:%S')] STOPPED by seq-gpu1b after seed 0 COOLED at epoch $(cat "$AIM_COOLED") (user 2026-09-21 ~19:58: seed 0 only); seeds 1-2 not continued" >> "$AIM_LOG"
  fi
  [ -s "$AIM_CODES" ] && [ "$AIM_CODES" -nt "$(dirname "$AIM_COOLED")/sae_native4096conv_m32768_k64_summary_e$(cat "$AIM_COOLED")_cool1.json" ] \
    && say "[1] AIM seed 0 COOLED at epoch $(cat "$AIM_COOLED"); corpus codes present ($(stat -c %s "$AIM_CODES") bytes); AIM unit stopped" \
    || say "WARNING [1] AIM seed 0 COOLED but its corpus codes are missing or older than cooldown 1 — the AIM matches will wait; GPU 1 continues"
else
  say "WARNING [1] the AIM unit ended WITHOUT seed 0 COOLED (last log line: $(tail -1 "$AIM_LOG" | cut -c1-160)); GPU 1 continues to the backfill"
fi
w=0
while [ "$(free1)" -lt 22000 ] || [ "$(apps1)" -ne 0 ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu1b $(date '+%m-%d %H:%M:%S')]   [2] waiting for GPU 1: free $(free1) MiB, compute apps $(apps1) (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
say "[2] GPU 1 free ($(free1) MiB, no compute process)"
w=0
until [ -s "$FD/extract_report.json" ] && [ "$FD/extract_report.json" -nt "$FD/conv_selection.marker" ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu1b $(date '+%m-%d %H:%M:%S')]   [3] waiting for the scene extraction (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
say "=== [4] scene backfill (identity re-check -> molmo2 -> lineage terms -> montages -> s47) ==="
/usr/bin/bash scripts/one_off/_run_scene_backfill_conv.sh >>"$LOG" 2>&1 && say "scene backfill rc=0" || say "WARNING: scene backfill rc!=0"
say "=== SEQ-GPU1B DONE ==="
