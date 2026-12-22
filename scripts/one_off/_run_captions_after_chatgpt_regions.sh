#!/usr/bin/env bash
# Restart the scene caption backfill after ChatGPT's region-discovery runs (user 2026-09-23 ~11:50, answering how the cards
# are shared after ChatGPT stopped the relaunched caption units at ~11:43: "ChatGPT's runs first").
# Waits until BOTH of ChatGPT's units are no longer active or activating (success or failure: the cards must not idle), then
# until both GPUs have no compute process on two readings 2 minutes apart (in case another GPU job was started meanwhile),
# then relaunches the caption queue exactly as before the crash: seq-gpu0b (gemma4, 5090), seq-gpu1c (scene backfill,
# molmo2 on the 4090), molmo2-split (second molmo2 lane on the 5090 after gemma4). Every lane resumes by uid.
# Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/captions_after_chatgpt.log
UNITS_WAIT="vitl-discovery-retry-20260923 native-7b-retry-20260923"
say(){ echo "[captions-after-chatgpt $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
busy(){ local u s; for u in $UNITS_WAIT; do s=$(systemctl --user is-active "$u" 2>/dev/null); case "$s" in active|activating|reloading) return 0;; esac; done; return 1; }
apps(){ nvidia-smi --query-compute-apps=gpu_bus_id,process_name --format=csv,noheader 2>/dev/null | /usr/bin/grep -vi gnome-remote-desktop | /usr/bin/grep -c . ; }
say "=== armed: waiting for ChatGPT's units ($UNITS_WAIT) ==="
w=0
while busy; do
  [ $((w % 3600)) -eq 0 ] && echo "[captions-after-chatgpt $(date '+%m-%d %H:%M:%S')]   waiting: $(for u in $UNITS_WAIT; do printf '%s=%s ' $u "$(systemctl --user is-active $u 2>/dev/null)"; done)(${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
say "ChatGPT's units ended: $(for u in $UNITS_WAIT; do printf '%s=%s/%s ' $u "$(systemctl --user show $u -p Result --value 2>/dev/null)" "$(systemctl --user show $u -p ExecMainStatus --value 2>/dev/null)"; done)"
ok=0; w=0
while [ $ok -lt 2 ]; do
  if [ "$(apps)" -eq 0 ]; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -lt 2 ] && { [ $((w % 1800)) -eq 0 ] && echo "[captions-after-chatgpt $(date '+%m-%d %H:%M:%S')]   waiting for both GPUs to be free (compute processes: $(apps)) (${w}s)" >> "$LOG"; sleep 120; w=$((w + 120)); }
done
say "both GPUs free; relaunching the caption queue"
for u in seq-gpu0b seq-gpu1c molmo2-split; do
  systemctl --user reset-failed "$u" 2>/dev/null
  if systemctl --user is-active --quiet "$u"; then say "  $u already active — left as is"; continue; fi
  case $u in
    seq-gpu0b) s=_run_seq_gpu0b.sh;; seq-gpu1c) s=_run_seq_gpu1c.sh;; molmo2-split) s=_run_molmo2_split_after_gemma4.sh;;
  esac
  systemd-run --user --unit="$u" -p ManagedOOMPreference=avoid --working-directory="$REPO" /usr/bin/bash "scripts/one_off/$s" \
    && say "  $u relaunched" || say "WARNING: $u did not start"
done
say "=== done ==="
