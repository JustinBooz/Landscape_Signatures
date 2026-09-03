#!/usr/bin/env bash
# Resume watcher v4 (user request 2026-07-08 evening): resume the paused F-1
# archfused lane after "the other tests I am running" finish. Fingerprinted at
# arm time as: Aria Studio + rerun (GPU) and the manual s09_hdbscan_aux run
# (CPU, not from any of our lanes). All three must be gone, plus GPU compute
# free, sustained for 15 consecutive minutes. They are ALREADY running, so a
# quiet-window-only gate cannot fire early. One-shot; Slack pings.
#
# The relaunched lane is the HARDENED one (MALLOC_ARENA_MAX=2, niced steps,
# 8-attempt rc-99/134/139 watchdog) and self-gates on sanity + GPU before any
# work; s04 resumes from its atomic per-shard checkpoint — no loss, no
# corruption possible (all checkpoint writes are tmp->rename atomic).
set -u

REPO=/home/jubooz/landscape_signatures
LOG=$REPO/bidirectional_model/checkpoints/resume_watcher.log
exec >>"$LOG" 2>&1

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[resume-watcher-f1v4] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

tests_running() {
    pgrep -af 'aria_studio|rerun_cli|Aria-' 2>/dev/null | grep -v pgrep | grep -q . && return 0
    pgrep -af 's09_hdbscan_aux' 2>/dev/null | grep -v pgrep | grep -q . && return 0
    return 1
}
gpu_compute_busy() {
    local apps
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
    [ "${apps:-0}" -gt 0 ]
}

notify "armed: resuming F-1 after Aria/rerun + s09_hdbscan_aux end + GPU free (15-min quiet window)"
cc=0
while true; do
    if tests_running || gpu_compute_busy; then cc=0; else cc=$((cc+1)); fi
    [ "$cc" -ge 15 ] && break
    sleep 60
done
notify "tests finished (quiet 15 min) — relaunching hardened F-1 lane"

systemctl --user reset-failed bidir-f1.service 2>/dev/null || true
systemd-run --user --unit=bidir-f1 -p ManagedOOMPreference=avoid \
    bash "$REPO/bidirectional_model/_run_f1_archfused.sh"
sleep 5
notify "F-1 relaunched (bidir-f1=$(systemctl --user is-active bidir-f1.service 2>&1)) — s04 resumes from its banked shard checkpoint"
