#!/usr/bin/env bash
# Resume watcher (user request 2026-07-06 evening): the paused bidir chain
# (bidir-vtexture -> bidir-varch -> bidir-phase5) resumes automatically as soon
# as the HISTORIC INFERENCE workflow is done.
#
# Two phases (historic inference was NOT yet running when this was armed):
#   A: wait for the workflow to APPEAR (the repo's established precise matcher:
#      processes under historic_inference/.venv; poll 60 s). If it never runs,
#      this watcher just waits — it never resumes early and never stomps.
#   B: once seen, wait until it has been GONE for 3 consecutive checks (~6 min
#      quiet window, tolerant of inter-stage gaps), then relaunch the chain.
#
# The relaunched lanes carry their OWN GPU-free + marker gates (so e.g. a
# running Blender still blocks them), and the extraction resumes from its
# checkpoint (20,096/108,314 at pause). One-shot: exits after relaunching.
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

# --- Phase A: wait for the historic workflow to start (unless already running)
if historic_running; then
    notify "historic inference already RUNNING — will resume the bidir chain when it finishes"
else
    notify "armed: waiting for historic inference to START (then to finish); bidir chain stays paused"
    while ! historic_running; do
        sleep 60
    done
    notify "historic inference detected — waiting for completion"
fi

# --- Phase B: gone for 3 consecutive checks (~6 min quiet window)
cc=0
while true; do
    if historic_running; then cc=0; else cc=$((cc+1)); fi
    [ "$cc" -ge 3 ] && break
    sleep 120
done
notify "historic inference finished (quiet 6 min) — relaunching the bidir chain"

# --- Relaunch the three lanes; their internal gates re-establish the ordering.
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
notify "bidir chain relaunched ($STATES) — extraction resumes at its checkpoint; varch + phase5 gated behind it"
