#!/usr/bin/env bash
# Resume watcher v3 (user request 2026-07-08): resume the paused F-1 archfused
# lane once the WEBAPP UPDATER is done.
#
#   Phase A — wait for a webapp-updater process to START (none running when
#     armed). Detector: any process matching webapp/ or prepare_data/extras,
#     EXCLUDING the always-on servers (serve.py, inference_server.py) — those
#     may be (re)started by the update and must not block the resume forever.
#   Phase B — updater gone AND GPU compute-free (gnome-remote-desktop excluded)
#     for 10 consecutive 60-s checks (~10-min quiet window). The relaunched
#     lane has its own 2x120s GPU gate as the second line of defense.
#   Then: relaunch bidir-f1 (skips materialize, passes the tag sanity gate,
#   resumes s04 from shard 3/8 — per-shard checkpoints) and exit. One-shot.
set -u

REPO=/home/jubooz/landscape_signatures
LOG=$REPO/bidirectional_model/checkpoints/resume_watcher.log
exec >>"$LOG" 2>&1

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[resume-watcher-f1] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

updater_running() {
    pgrep -af 'webapp/|prepare_data|prepare_extras' 2>/dev/null \
        | grep -v pgrep | grep -vE 'serve\.py|inference_server' | grep -q .
}
gpu_compute_busy() {
    local apps
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
    [ "${apps:-0}" -gt 0 ]
}

if updater_running; then
    notify "webapp updater already RUNNING — will resume F-1 when it finishes"
else
    notify "armed: waiting for the webapp updater to START, then finish; F-1 stays paused (s04 checkpointed at shard 2/8)"
    while ! updater_running; do
        sleep 60
    done
    notify "webapp updater detected — waiting for completion (10-min quiet window)"
fi

cc=0
while true; do
    if updater_running || gpu_compute_busy; then cc=0; else cc=$((cc+1)); fi
    [ "$cc" -ge 10 ] && break
    sleep 60
done
notify "webapp updater finished (quiet 10 min) — relaunching F-1 archfused lane"

systemctl --user reset-failed bidir-f1.service 2>/dev/null || true
systemd-run --user --unit=bidir-f1 -p ManagedOOMPreference=avoid \
    bash "$REPO/bidirectional_model/_run_f1_archfused.sh"
sleep 5
notify "F-1 relaunched (bidir-f1=$(systemctl --user is-active bidir-f1.service 2>&1)) — s04 resumes from shard 3/8"
