#!/usr/bin/env bash
# Isolated resumable Zug collection. Invoke through the central RAM gate (12 GiB).
# Existing live providers/services are untouched. Each provider failure is logged;
# other providers still proceed. Repeat the driver to retry incomplete stages.
set -uo pipefail
cd /home/jubooz/landscape_signatures
ZUG_PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ZUG_WORK=${ZUG_WORK:-v2_data/zug_wsl_20261102}
ZUG_HELD=${ZUG_HELD:-$ZUG_WORK/held_national_provider_ids.parquet}
ZUG_RPS=${ZUG_RPS:-2}
ZUG_PREVIEW=${ZUG_PREVIEW:-10}
ZUG_BATCH=${ZUG_BATCH:-100}
ZUG_GOOGLE_BATCH=${ZUG_GOOGLE_BATCH:-25}
ZUG_DISCOVERY_BATCH=${ZUG_DISCOVERY_BATCH:-250}
mkdir -p "$ZUG_WORK/logs"
if [[ ! -s "$ZUG_HELD" ]]; then
  echo "Nationwide held-ID inventory is not ready: $ZUG_HELD" >&2
  exit 2
fi
ZUG_BASE=("$ZUG_PY" scripts/zug_wsl/acquisition.py --aoi "$ZUG_WORK/study_area_union_2056.geojson" --work "$ZUG_WORK" --held "$ZUG_HELD" --rps "$ZUG_RPS")
ZUG_RUN=$(date -u +%Y%m%dT%H%M%SZ)
ZUG_ERRORS=0
cooldown_seconds() {
  "$ZUG_PY" scripts/zug_wsl/driver_state.py "$ZUG_WORK/acquisition.sqlite" "$@"
}
wait_for_cooldown() {
  local remaining
  remaining=$(cooldown_seconds)
  [[ "$remaining" -gt 0 ]] || return 1
  echo "[$(date -u +%FT%TZ)] Only deferred work made no progress; waiting for a provider cooldown to expire (${remaining}s)."
  local deadline=$((SECONDS+remaining))
  while [[ "$SECONDS" -lt "$deadline" ]]; do
    remaining=$((deadline-SECONDS))
    if [[ "$remaining" -gt 60 ]]; then remaining=60; fi
    sleep "$remaining"
  done
}
phase() {
  local label=$1; shift
  local logfile="$ZUG_WORK/logs/${ZUG_RUN}_${label}.log"
  local provider='' previous='' value remaining result
  for value in "$@"; do
    if [[ "$previous" == '--providers' ]]; then provider=$value; fi
    previous=$value
  done
  remaining=0
  if [[ -n "$provider" && -f "$ZUG_WORK/acquisition.sqlite" ]]; then
    remaining=$(cooldown_seconds --provider "$provider")
  fi
  if [[ "$remaining" -gt 0 ]]; then
    result=75
    echo "[$(date -u +%FT%TZ)] $label deferred for ${remaining}s; other providers continue" | tee "$logfile"
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$label" "$result" "$logfile" >> "$ZUG_WORK/logs/phase_receipts.tsv"
    return 0
  fi
  echo "[$(date -u +%FT%TZ)] $label started; $logfile"
  "${ZUG_BASE[@]}" "$@" > "$logfile" 2>&1
  result=$?
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$label" "$result" "$logfile" >> "$ZUG_WORK/logs/phase_receipts.tsv"
  echo "[$(date -u +%FT%TZ)] $label exit=$result"
  if [[ $result != 0 && $result != 75 ]]; then ZUG_ERRORS=$((ZUG_ERRORS+1)); fi
}
# Deliver inspectable new images early, before the complete multi-provider sweep.
phase mapillary_inventory --stage inventory --providers mapillary
phase mapillary_preview --stage fetch --providers mapillary --limit "$ZUG_PREVIEW"
phase apple_inventory --stage inventory --providers apple
phase apple_preview --stage fetch --providers apple --limit "$ZUG_PREVIEW"
phase google_inventory --stage inventory --providers google --inventory-limit "$ZUG_DISCOVERY_BATCH"
phase google_preview --stage fetch --providers google --limit "$ZUG_GOOGLE_BATCH"
phase panoramax_inventory --stage inventory --providers panoramax
phase flickr_inventory --stage inventory --providers flickr
phase commons_inventory --stage inventory --providers commons
# Read a compact progress signature. Requests alone do not constitute progress:
# permanent provider errors must not keep a retry loop alive indefinitely.
progress() {
  "$ZUG_PY" - "$ZUG_WORK/acquisition.sqlite" <<'PY'
import json,sqlite3,sys
db=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
print(json.dumps([db.execute('select provider,held,status,count(*) from candidates group by provider,held,status order by provider,held,status').fetchall(),db.execute("select provider,count(*) from tiles where status='done' group by provider order by provider").fetchall()]))
PY
}
google_coverage_complete() {
  "$ZUG_PY" - "$ZUG_WORK/acquisition.sqlite" <<'PY'
import json,sqlite3,sys
db=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
row=db.execute("select value from state where key='discovery:google:inventory'").fetchone()
sys.exit(0 if row and json.loads(row[0]).get('complete') else 1)
PY
}
# Rotate bounded source batches. A large provider or historical catalogue cannot
# prevent other providers from delivering usable imagery for the experiment.
ZUG_ROUND=0
while true; do
  ZUG_BEFORE=$(progress)
  ZUG_ROUND=$((ZUG_ROUND+1))
  phase "round${ZUG_ROUND}_mapillary" --stage fetch --providers mapillary --limit "$ZUG_BATCH"
  phase "round${ZUG_ROUND}_apple" --stage fetch --providers apple --limit "$ZUG_BATCH"
  phase "round${ZUG_ROUND}_google_inventory" --stage inventory --providers google --inventory-limit "$ZUG_DISCOVERY_BATCH"
  phase "round${ZUG_ROUND}_google" --stage fetch --providers google --limit "$ZUG_GOOGLE_BATCH"
  phase "round${ZUG_ROUND}_flickr" --stage fetch --providers flickr --limit "$ZUG_BATCH"
  phase "round${ZUG_ROUND}_commons" --stage fetch --providers commons --limit "$ZUG_BATCH"
  if google_coverage_complete; then
    phase "round${ZUG_ROUND}_google_history" --stage history --providers google --history-limit "$ZUG_DISCOVERY_BATCH"
  fi
  "$ZUG_PY" scripts/zug_wsl/report.py >> "$ZUG_WORK/logs/${ZUG_RUN}_report_refresh.log" 2>&1
  if [[ "$(progress)" == "$ZUG_BEFORE" ]]; then
    if wait_for_cooldown; then continue; fi
    # A failed prefix can fill a bounded batch. Give the complete remaining set
    # one finite pass so later failures also receive their retry opportunity.
    for ZUG_PROVIDER in mapillary apple google flickr commons; do
      phase "final_retry_${ZUG_PROVIDER}" --stage fetch --providers "$ZUG_PROVIDER" --limit 0
    done
    if wait_for_cooldown; then continue; fi
    echo "No progress in a bounded round; one final full retry pass finished. Inspect remaining failed/incomplete ledger entries."
    break
  fi
done
phase report --stage report
if [[ $ZUG_ERRORS != 0 ]]; then
  echo "$ZUG_ERRORS phases need inspection; see phase_receipts.tsv. Completed artifacts are resumable."
  exit 1
fi
