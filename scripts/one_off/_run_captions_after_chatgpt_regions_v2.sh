#!/usr/bin/env bash
# Replaces _run_captions_after_chatgpt_regions.sh (2026-09-23 12:3x). The first waiter watched the unit names ChatGPT launched
# at 11:44 (vitl-discovery-retry-20260923 / native-7b-retry-20260923); ChatGPT replaced them at 11:47 with
# vitl-discovery-gpu1-20260923 / native-7b-gpu1-20260923 and two enabled reboot-resume units, so the first waiter saw "ended"
# and was only waiting for idle GPUs, which could have put molmo2 on the 4090 between two GPU stages of ChatGPT's chain.
# User 2026-09-23 11:46:18 "ChatGPT's runs first" (the 4090 is ChatGPT's region chain; gemma4 has the 5090 since 11:53:14).
# Gate for the molmo2 lanes: ChatGPT's native-7B arm has written its final receipt
#   graph_pipeline/outputs_v2_7b/content_regions_native_P_20260922/compare.done.json
# and none of ChatGPT's four units is active; OR none of them has been active for 3 hours (longer than ChatGPT's 2-hour
# heartbeat, so a retry by ChatGPT still comes first, but the card does not idle forever on a dead chain). Then the 4090 must
# show no compute process on two readings 2 minutes apart. Relaunches seq-gpu1c (molmo2 on the 4090 via the scene backfill)
# and molmo2-split (second molmo2 lane on the 5090 once gemma4 is done), each only if not already active.
# Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/captions_after_chatgpt.log
UNITS_WAIT="vitl-discovery-gpu1-20260923 native-7b-gpu1-20260923 vitl-discovery-resume native-7b-discovery-resume"
RECEIPT=$REPO/graph_pipeline/outputs_v2_7b/content_regions_native_P_20260922/compare.done.json
QUIET_S=10800
say(){ echo "[captions-after-chatgpt-v2 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
any_active(){ local u s; for u in $UNITS_WAIT; do s=$(systemctl --user is-active "$u" 2>/dev/null); case "$s" in active|activating|reloading) return 0;; esac; done; return 1; }
apps1(){ nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader 2>/dev/null | /usr/bin/grep -c "$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i 1 | tr -d ' ')"; }
state(){ for u in $UNITS_WAIT; do printf '%s=%s ' "$u" "$(systemctl --user is-active "$u" 2>/dev/null)"; done; printf 'receipt=%s' "$([ -s "$RECEIPT" ] && echo yes || echo no)"; }
say "=== armed (v2): molmo2 waits for ChatGPT's native-7B receipt or ${QUIET_S}s with no ChatGPT unit active ==="
quiet=0; w=0
while :; do
  if any_active; then quiet=0
  else
    [ -s "$RECEIPT" ] && { say "ChatGPT's chain finished: $(state)"; break; }
    quiet=$((quiet + 60))
    [ $quiet -ge $QUIET_S ] && { say "WARNING: no ChatGPT unit active for ${QUIET_S}s and no receipt — releasing the 4090 to molmo2: $(state)"; break; }
  fi
  [ $((w % 3600)) -eq 0 ] && echo "[captions-after-chatgpt-v2 $(date '+%m-%d %H:%M:%S')]   waiting: $(state) quiet ${quiet}s (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
ok=0; w=0
while [ $ok -lt 2 ]; do
  if [ "$(apps1)" -eq 0 ]; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -lt 2 ] && { [ $((w % 1800)) -eq 0 ] && echo "[captions-after-chatgpt-v2 $(date '+%m-%d %H:%M:%S')]   waiting for the 4090 to be free (compute processes: $(apps1)) (${w}s)" >> "$LOG"; sleep 120; w=$((w + 120)); }
done
say "4090 free; relaunching the molmo2 lanes"
for u in seq-gpu1c molmo2-split; do
  systemctl --user reset-failed "$u" 2>/dev/null
  if systemctl --user is-active --quiet "$u"; then say "  $u already active — left as is"; continue; fi
  case $u in seq-gpu1c) s=_run_seq_gpu1c.sh;; molmo2-split) s=_run_molmo2_split_after_gemma4.sh;; esac
  systemd-run --user --unit="$u" -p ManagedOOMPreference=avoid --working-directory="$REPO" /usr/bin/bash "scripts/one_off/$s" \
    && say "  $u relaunched" || say "WARNING: $u did not start"
done
say "=== done ==="
