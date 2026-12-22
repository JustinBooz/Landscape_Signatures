#!/usr/bin/env bash
# Rolling frozen-feature production over every eligible downloaded Zug capture.
# Persistent user unit (systemd-run --user). Each cycle: prepare (registry append)
# -> national CPU shards and the native7B GPU batch in parallel, each admitted by
# the central RAM gate -> ledger. Loops until $STORE/STOP exists. The collector is
# never touched; this driver only reads its atomic exports and the read-only DB.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
STORE=${ZUG_FEATURE_STORE:-/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102/features}
SHARDS=${ZUG_SHARDS:-8}            # certified 2026-11-03: concurrent shards are bit-identical; 3.8 GiB RSS, ~17 s/view each
CARD=${ZUG_CARD:-5090}
NATIVE_MODE=${ZUG_NATIVE_MODE:-native7b-batch}   # load-once batch (certified against the per-call worker) or native7b
SLEEP=${ZUG_FEATURES_SLEEP:-1800}
NEED_CPU=${ZUG_NEED_CPU:-6}
NEED_GPU=${ZUG_NEED_GPU:-40}
export SETTLE_S=${ZUG_SETTLE_S:-120}
mkdir -p "$STORE/logs"
exec >> "$STORE/logs/driver.log" 2>&1
exec 8>"$STORE/.driver.lock"
flock -n 8 || { echo "feature driver already running"; exit 2; }
stamp() { date -u +%Y%m%dT%H%M%SZ; }
receipt() { printf '%s\t%s\t%s\n' "$(stamp)" "$1" "$2" >> "$STORE/logs/phase_receipts.tsv"; }
phase() {
  local need=$1 label=$2; shift 2
  echo "[$(stamp)] $label queued (need ${need}G)"
  bash scripts/one_off/_gated_run.sh "$need" "zug-features-$label" "$@"
  local rc=$?
  receipt "$label" "$rc"
  echo "[$(stamp)] $label exit=$rc"
  return $rc
}
CYCLE=0
while [[ ! -f "$STORE/STOP" ]]; do
  CYCLE=$((CYCLE+1))
  echo "[$(stamp)] cycle $CYCLE"
  phase 8 prepare "$PY" scripts/zug_wsl/features.py prepare > "$STORE/logs/prepare_$(stamp).log" 2>&1
  phase 4 derive "$PY" scripts/zug_wsl/features.py derive > "$STORE/logs/derive_$(stamp).log" 2>&1
  pids=()
  for k in $(seq 0 $((SHARDS-1))); do
    (
      log="$STORE/logs/national_${k}of${SHARDS}_$(stamp).log"
      bash scripts/one_off/_gated_run.sh "$NEED_CPU" "zug-features-national-$k" \
        env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
        "$PY" scripts/zug_wsl/features.py national-cpu --shard "$k/$SHARDS" > "$log" 2>&1
      receipt "national-$k" "$?"
    ) &
    pids+=($!)
  done
  (
    log="$STORE/logs/native7b_$(stamp).log"
    bash scripts/one_off/_gated_run.sh "$NEED_GPU" "zug-features-native7b" \
      "$PY" scripts/zug_wsl/features.py "$NATIVE_MODE" --card "$CARD" --threads 4 > "$log" 2>&1
    receipt "native7b" "$?"
  ) &
  pids+=($!)
  wait "${pids[@]}"
  phase 8 ledger "$PY" scripts/zug_wsl/features.py ledger --card "$CARD" > "$STORE/logs/ledger_$(stamp).log" 2>&1
  "$PY" scripts/zug_wsl/report.py >> "$STORE/logs/report_$(stamp).log" 2>&1 || true
  echo "[$(stamp)] cycle $CYCLE done; sleeping ${SLEEP}s unless STOP appears"
  waited=0
  while [[ $waited -lt $SLEEP && ! -f "$STORE/STOP" ]]; do sleep 60; waited=$((waited+60)); done
done
echo "[$(stamp)] STOP present; driver exits"
