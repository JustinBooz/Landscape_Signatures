#!/usr/bin/bash
# GPU handover v6 (2026-08-14): order-independent state machine (replaces v5
# after gemma4 stayed on transformers — qwen35-serve now likely finishes
# FIRST; v5 would have idled the 4090 waiting on gemma4).
#   qwen35 DONE, molmo2 not started       -> molmo2 bootstrap-then-serve on 4090
#   gemma4 DONE, qwen35 still running     -> qwen35 serve migrates 4090->5090,
#                                            molmo2 starts on 4090
#   gemma4 DONE, molmo2 running on 4090   -> molmo2 migrates to 5090
#   all three DONE                        -> log 26B pooled-lane readiness
set -u
R=/home/jubooz/landscape_signatures
C=$R/v2_data/caption_campaign/captions
LOG=$R/v2_data/logs/gpu_handover.log
say() { echo "[handover6 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
d() { [ -f "$C/arm-empty_$1.DONE.json" ]; }
MOLMO_STARTED=0; MOLMO_GPU=""; QWEN_MIGRATED=0; MOLMO_MIGRATED=0
say "armed (v6 state machine)"
while :; do
  if d qwen35 && ! d gemma4 && [ $MOLMO_STARTED -eq 0 ]; then
    say "qwen35 DONE first -> molmo2 to 4090 (gemma4 still on 5090)"
    systemd-run --user --unit=camp-serve-molmo2 -p ManagedOOMPreference=avoid \
      bash $R/scripts/archive_ingestion/_molmo2_bootstrap.sh 1
    MOLMO_STARTED=1; MOLMO_GPU=1
  fi
  if d gemma4 && ! d qwen35 && [ $QWEN_MIGRATED -eq 0 ]; then
    say "gemma4 DONE first -> qwen35 serve to 5090, molmo2 to 4090"
    systemctl --user stop camp-serve-qwen35 2>/dev/null; sleep 30
    systemctl --user reset-failed camp-serve-qwen35 2>/dev/null
    systemd-run --user --unit=camp-serve-qwen35 -p ManagedOOMPreference=avoid \
      bash $R/scripts/archive_ingestion/_campaign_serve.sh qwen35 0
    QWEN_MIGRATED=1
    if [ $MOLMO_STARTED -eq 0 ]; then
      systemd-run --user --unit=camp-serve-molmo2 -p ManagedOOMPreference=avoid \
        bash $R/scripts/archive_ingestion/_molmo2_bootstrap.sh 1
      MOLMO_STARTED=1; MOLMO_GPU=1
    fi
  fi
  if d gemma4 && d qwen35 && [ $MOLMO_STARTED -eq 1 ] && [ "$MOLMO_GPU" = "1" ] \
     && [ $MOLMO_MIGRATED -eq 0 ] && ! d molmo2; then
    say "gemma4+qwen35 DONE -> molmo2 migrates to 5090"
    systemctl --user stop camp-serve-molmo2 2>/dev/null; sleep 30
    systemctl --user reset-failed camp-serve-molmo2 2>/dev/null
    systemd-run --user --unit=camp-serve-molmo2 -p ManagedOOMPreference=avoid \
      bash $R/scripts/archive_ingestion/_molmo2_bootstrap.sh 0
    MOLMO_MIGRATED=1; MOLMO_GPU=0
  fi
  if d gemma4 && d qwen35 && [ $MOLMO_STARTED -eq 0 ]; then
    say "gemma4+qwen35 DONE, molmo2 not started -> molmo2 straight to 5090"
    systemd-run --user --unit=camp-serve-molmo2 -p ManagedOOMPreference=avoid \
      bash $R/scripts/archive_ingestion/_molmo2_bootstrap.sh 0
    MOLMO_STARTED=1; MOLMO_GPU=0; MOLMO_MIGRATED=1
  fi
  if d gemma4 && d qwen35 && d molmo2; then
    say "ALL THREE LANES DRAINED — both GPUs free; gemma4-26B-A4B pooled headline lane ready for manual start"
    break
  fi
  sleep 300
done
