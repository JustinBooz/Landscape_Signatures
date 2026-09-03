#!/usr/bin/bash
# GPU handover v2 (user, 2026-08-14): gemma4 DONE -> qwen35 moves to 5090 +
# molmo2 HALF-A starts on 4090; qwen35 DONE -> molmo2 HALF-B starts on 5090.
# Halves are a deterministic row-parity split with separate outputs (no
# shared-append races); merge at analysis time.
set -u
R=/home/jubooz/landscape_signatures
C=$R/v2_data/caption_campaign
GP=$R/graph_pipeline
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
LOG=$R/v2_data/logs/gpu_handover.log
say() { echo "[handover2 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
launch_molmo() { local half=$1 gpu=$2
  systemd-run --user --unit=camp-gen-molmo2-$half -p ManagedOOMPreference=avoid \
    /usr/bin/bash -c "for a in \$(seq 1 30); do
      env LANDSCAPE_VARIANT=7b_v2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu \
        CAMPAIGN_FRAMES_DIR=$C/molmo_split_$half \
        CAMPAIGN_JPG_DIR=$C/images CAMPAIGN_OUT_DIR=$C/captions_molmo_$half \
        $PY_VLM $GP/vlm_ablation.py generate --arm empty --model molmo2 \
        >> $R/v2_data/logs/campaign_gen_molmo2_$half.log 2>&1 && break
      sleep 60; done"
}
say "handover2 armed: waiting for gemma4 DONE"
while [ ! -f "$C/captions/arm-empty_gemma4.DONE.json" ]; do sleep 300; done
say "gemma4 DONE -> qwen35 to 5090, molmo2-A to 4090"
systemctl --user stop camp-gen-qwen35; sleep 20
systemctl --user reset-failed camp-gen-qwen35 2>/dev/null
systemd-run --user --unit=camp-gen-qwen35 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_campaign_gen.sh qwen35 0
launch_molmo a 1
say "waiting for qwen35 DONE"
while [ ! -f "$C/captions/arm-empty_qwen35.DONE.json" ]; do sleep 300; done
say "qwen35 DONE -> molmo2-B to 5090"
launch_molmo b 0
say "handover2 complete: molmo2 on BOTH GPUs"
