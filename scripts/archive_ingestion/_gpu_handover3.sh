#!/usr/bin/bash
# GPU handover v3 (user, 2026-08-14 — SIMPLE MIGRATION, no split):
#   gemma4 DONE -> qwen35 migrates 4090->5090; molmo2 starts on 4090
#   qwen35 DONE -> molmo2 migrates 4090->5090 (append-only resume);
#                  4090 idles for user / follow-up work
set -u
R=/home/jubooz/landscape_signatures
C=$R/v2_data/caption_campaign
LOG=$R/v2_data/logs/gpu_handover.log
say() { echo "[handover3 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "armed: waiting for gemma4 DONE"
while [ ! -f "$C/captions/arm-empty_gemma4.DONE.json" ]; do sleep 300; done
say "gemma4 DONE -> qwen35 to 5090, molmo2 to 4090"
systemctl --user stop camp-gen-qwen35; sleep 20
systemctl --user reset-failed camp-gen-qwen35 2>/dev/null
systemd-run --user --unit=camp-gen-qwen35 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_campaign_gen.sh qwen35 0
systemd-run --user --unit=camp-gen-molmo2 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_campaign_gen.sh molmo2 1
say "waiting for qwen35 DONE"
while [ ! -f "$C/captions/arm-empty_qwen35.DONE.json" ]; do sleep 300; done
say "qwen35 DONE -> molmo2 migrates to 5090"
systemctl --user stop camp-gen-molmo2; sleep 20
systemctl --user reset-failed camp-gen-molmo2 2>/dev/null
systemd-run --user --unit=camp-gen-molmo2 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_campaign_gen.sh molmo2 0
say "handover3 complete: molmo2 on 5090; 4090 free"
