#!/bin/bash
# DOC-SYNC WATCHER (read-only). Blocks until something the documentation agent
# should act on happens, then prints a one-line reason and EXITS. Exiting re-invokes
# the agent (it is launched as a harness-tracked background job). It schedules NO
# compute and touches NO state — it only watches. The agent's .doc_sync_state.json
# is the source of truth for what has actually been documented/synced.
#
# Exit reasons (printed to stdout):
#   NEW_MARKER <name> ...   a *.marker appeared that was not present at launch
#   SUPERVISOR_GONE         the overnight compute supervisor process is no longer running
#   GIVING_UP <line>        the supervisor logged that a lane exhausted its retries
#   HEARTBEAT               periodic wake (no event) so the agent can health-check
set -uo pipefail
PIPE=/home/jubooz/landscape_signatures/graph_pipeline
cd "$PIPE" || exit 1
POLL=60
HEARTBEAT=3000   # ~50 min: a no-event wake so the agent re-checks health overnight

baseline=$(ls -1 *.marker 2>/dev/null | sort | tr '\n' ' ')
start=$(date +%s)

while true; do
  now=$(ls -1 *.marker 2>/dev/null | sort | tr '\n' ' ')
  if [ "$now" != "$baseline" ]; then
    new=$(comm -13 <(printf '%s\n' $baseline) <(printf '%s\n' $now) | tr '\n' ' ')
    echo "NEW_MARKER $new"
    exit 10
  fi
  if ! pgrep -f _overnight_supervisor.sh >/dev/null 2>&1; then
    echo "SUPERVISOR_GONE"
    exit 20
  fi
  if line=$(grep -m1 "giving up" overnight_supervisor.log 2>/dev/null); then
    echo "GIVING_UP $line"
    exit 30
  fi
  if [ $(( $(date +%s) - start )) -ge "$HEARTBEAT" ]; then
    echo "HEARTBEAT"
    exit 0
  fi
  sleep "$POLL"
done
