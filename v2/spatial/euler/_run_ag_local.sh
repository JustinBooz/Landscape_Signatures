#!/usr/bin/bash
# Off-cluster fetch of the AGIS municipalities that exceed Euler's proxied-stream cap (fetch_ag.MAX_BYTES,
# 2026-09-05): the API serves one on-demand zip per municipality and Euler's proxy drops every stream at
# ~1200 s (=> ~9.5 GB), so the 42 municipalities above that (out/ag_local_list.txt, 783 GB of archives) are
# fetched here, where the stream has no cap (Aarau ran 39+ min). Two passes over the list (second pass =
# retry of failures), 120 s between municipalities (API rate limit), free-space guard on the root partition.
# Resumable: fetch_ag skips a municipality whose provenance.json exists. Launch via systemd-run --user
# (long job): systemd-run --user --unit ag-local -p ManagedOOMPreference=avoid /usr/bin/bash v2/spatial/euler/_run_ag_local.sh
set -uo pipefail
cd /home/jubooz/landscape_signatures/v2/spatial/euler
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export AG_MAX_RATE=${AG_MAX_RATE:-0} AG_RETRY_SLEEP_LARGE=${AG_RETRY_SLEEP_LARGE:-900}   # 2026-09-06 02:30: NO throttle (throttled streams die at 1 GiB); slow retries stay
LOG=/home/jubooz/landscape_signatures/v2_data/logs/ag_local.log
LIST=out/ag_local_list.txt
MIN_FREE_GB=${MIN_FREE_GB:-250}          # root partition; a 78 GB zip + one extracted tile + LAZ stays far below this
WAIT_PID=${WAIT_PID:-}                   # an already-running fetch of the first municipality (Aarau, pid from the fallback test)
say() { echo "[ag-local $(date '+%F %T')] $*" | tee -a "$LOG"; }
if [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; then
  say "waiting for pid $WAIT_PID (running fetch) to finish"; while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
refresh_deferred() {                    # municipalities Euler deferred (Content-Length > its proxied-stream cap) join the local list
  ssh -o ConnectTimeout=20 jubooz@euler.ethz.ch 'for f in /cluster/scratch/jubooz/spatial/cantonal/ag_lidar2024/_municipalities/*/provenance.json.deferred; do [ -f "$f" ] && python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[\"municipality\"])" "$f"; done' 2>/dev/null \
    | while IFS= read -r m; do [ -n "$m" ] && ! /usr/bin/grep -qxF "$m" "$LIST" && { echo "$m" >> "$LIST"; say "added deferred: $m"; }; done
}
for pass in 1 2; do
  refresh_deferred
  while IFS= read -r name; do
    [ -z "$name" ] && continue
    d="out/cantonal/ag_lidar2024/_municipalities/$(echo "$name" | sed -E 's/[^A-Za-z0-9_.-]/_/g')"
    [ -f "$d/provenance.json" ] && continue
    while [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt "$MIN_FREE_GB" ]; do say "free space < ${MIN_FREE_GB}G — waiting"; sleep 600; done
    say "pass $pass: $name"
    "$PY" fetch_ag.py --municipality "$name" --root out >> "$LOG" 2>&1
    sleep 600
  done < "$LIST"
done
n_ok=$(ls out/cantonal/ag_lidar2024/_municipalities/*/provenance.json 2>/dev/null | wc -l)
say "done: $n_ok municipalities with provenance.json locally; failures: $(ls out/cantonal/ag_lidar2024/_municipalities/*/provenance.json.failed 2>/dev/null | wc -l)"
