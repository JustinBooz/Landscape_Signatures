#!/usr/bin/bash
# GPU handover v5 (2026-08-14): serve-engine topology (replaces v3 after the
# engine throughput upgrade). SIMPLE MIGRATION, no split (user):
#   gemma4 DONE  -> qwen35 serve lane migrates 4090->5090;
#                   molmo2 bootstrap-then-serve starts on 4090
#   qwen35 DONE  -> molmo2 lane migrates 4090->5090
#   molmo2 DONE  -> both GPUs free; log readiness for the pooled
#                   gemma4-26B-A4B headline lane (manual start — new
#                   instrument, needs its own registry entry + preflight)
set -u
R=/home/jubooz/landscape_signatures
C=$R/v2_data/caption_campaign
LOG=$R/v2_data/logs/gpu_handover.log
say() { echo "[handover5 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "armed: waiting for gemma4 DONE"
while [ ! -f "$C/captions/arm-empty_gemma4.DONE.json" ]; do sleep 300; done
if [ ! -f "$C/captions/arm-empty_qwen35.DONE.json" ]; then
  say "gemma4 DONE -> qwen35 serve to 5090, molmo2 to 4090"
  systemctl --user stop camp-serve-qwen35 2>/dev/null; sleep 30
  systemctl --user reset-failed camp-serve-qwen35 2>/dev/null
  systemd-run --user --unit=camp-serve-qwen35 -p ManagedOOMPreference=avoid \
    bash $R/scripts/archive_ingestion/_campaign_serve.sh qwen35 0
else
  say "gemma4 DONE and qwen35 already DONE -> molmo2 straight to 5090"
fi
systemd-run --user --unit=camp-serve-molmo2 -p ManagedOOMPreference=avoid \
  bash $R/scripts/archive_ingestion/_molmo2_bootstrap.sh 1
say "waiting for qwen35 DONE"
while [ ! -f "$C/captions/arm-empty_qwen35.DONE.json" ]; do sleep 300; done
if [ ! -f "$C/captions/arm-empty_molmo2.DONE.json" ]; then
  say "qwen35 DONE -> molmo2 migrates to 5090"
  systemctl --user stop camp-serve-molmo2 2>/dev/null; sleep 30
  systemctl --user reset-failed camp-serve-molmo2 2>/dev/null
  systemd-run --user --unit=camp-serve-molmo2 -p ManagedOOMPreference=avoid \
    bash $R/scripts/archive_ingestion/_molmo2_bootstrap.sh 0
fi
say "waiting for molmo2 DONE"
while [ ! -f "$C/captions/arm-empty_molmo2.DONE.json" ]; do sleep 300; done
say "ALL THREE LANES DRAINED — both GPUs free; gemma4-26B-A4B pooled headline lane ready for manual start"
