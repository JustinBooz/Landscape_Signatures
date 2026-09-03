#!/usr/bin/env bash
# Resume watcher v2 (user request 2026-07-07): resume the paused bidir chain
# once BOTH the ANIMATION work (Blender) and the HISTORIC INFERENCE pipeline
# (run after the user's final edits) are finished.
#
# Semantics:
#   Phase A — wait for the historic-inference pipeline to START (it was not
#     running when armed; the user is making final edits first). Poll 60 s.
#     Never fires early: if the run never happens, this just waits.
#   Phase B — wait until ALL of the following hold for 30 consecutive 60-s
#     checks (a 30-minute quiet window, tolerant of edit-run iteration gaps
#     and animation breaks):
#       - no historic_inference/.venv processes,
#       - no Blender processes,
#       - no GPU compute apps (gnome-remote-desktop excluded).
#   Then relaunch bidir-vtexture -> bidir-varch -> bidir-phase5 (their own
#   marker/GPU gates re-establish ordering and final GPU protection) and exit.
#
# Extraction resumes from its checkpoint (65,478/108,314 at pause).
set -u

REPO=/home/jubooz/landscape_signatures
LOG=$REPO/bidirectional_model/checkpoints/resume_watcher.log
exec >>"$LOG" 2>&1

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[resume-watcher] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

historic_running() {
    pgrep -af 'historic_inference/.venv' 2>/dev/null | grep -qv pgrep
}
blender_running() {
    pgrep -x blender >/dev/null 2>&1 && return 0
    pgrep -af '/snap/blender' 2>/dev/null | grep -qv pgrep
}
gpu_compute_busy() {
    local apps
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
    [ "${apps:-0}" -gt 0 ]
}
all_quiet() {
    historic_running && return 1
    blender_running && return 1
    gpu_compute_busy && return 1
    return 0
}

# --- Phase A: the historic pipeline must RUN (post-final-edits) before we count it done
if historic_running; then
    notify "historic inference already RUNNING — waiting for it (and animations) to finish"
else
    notify "armed: waiting for the historic-inference run to START (after final edits); animations (Blender) also gate the resume; chain stays paused"
    while ! historic_running; do
        sleep 60
    done
    notify "historic inference detected — now waiting for it + animations to finish (30-min quiet window)"
fi

# --- Phase B: 30 consecutive quiet checks (historic gone, Blender gone, GPU compute-free)
cc=0
while true; do
    if all_quiet; then cc=$((cc+1)); else cc=0; fi
    [ "$cc" -ge 30 ] && break
    sleep 60
done
notify "historic inference + animations finished (quiet 30 min) — relaunching the bidir chain"

for u in bidir-vtexture bidir-varch bidir-phase5; do
    systemctl --user reset-failed "$u.service" 2>/dev/null || true
done
systemd-run --user --unit=bidir-vtexture -p ManagedOOMPreference=avoid \
    bash "$REPO/bidirectional_model/_run_vtexture_extraction.sh"
systemd-run --user --unit=bidir-varch -p ManagedOOMPreference=avoid \
    bash "$REPO/bidirectional_model/_run_varch_extraction.sh"
systemd-run --user --unit=bidir-phase5 -p ManagedOOMPreference=avoid \
    bash "$REPO/bidirectional_model/_run_phase5_arch.sh"

sleep 5
STATES=$(for u in bidir-vtexture bidir-varch bidir-phase5; do
    printf '%s=%s ' "$u" "$(systemctl --user is-active $u.service 2>&1)"
done)
notify "bidir chain relaunched ($STATES) — extraction resumes at 65,478/108,314; varch + phase5 gated behind it"
