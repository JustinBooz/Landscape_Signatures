#!/usr/bin/env bash
# Biel field campaign 2, lane 4090 read-outs (2026-10-17: EXTERNAL_1, the frozen bundle's disk, dropped off the USB bus at 12:50 and the user
# is away; the 4090 cannot fit without it, so it takes over the GPU read-outs that need no bundle: the fold adapters' region_fold:3 read-outs
# (the unseen-adapter claim) on their completed local caches, exactly as the 5090 watch loop would run them, with the same function block,
# heads, registry, caps, gate and card lock as _run_campaign2_20261016.sh (reproduced verbatim below). Order is REVERSED so the two lanes
# meet in the middle; a run another worker already holds (run.lock) is left to it; completed runs are skipped. Campaign clock preserved.
# The production-scale guarded fits stay with _run_campaign2_4090_continue_20261017.sh, gated on the disk's return.
#   bash scripts/biel_field/_run_campaign2_4090_readouts_20261017.sh 4090          # outer: enters the memory gate as the original lane did
set -u
LANE=${1:?lane: 4090 | 5090}; R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; OUT=$R/v2_data/biel_field_campaign2_20261016; CAMP1=$R/v2_data/biel_field_campaign_20261015
COPY=/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy; U4090=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310; U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef
RECIPE16=$R/config/biel_field_recipe_20261016.json; REG=$R/config/biel_field_readout_registry_20261016.json
CORE=incumbent_k8_ambient,decoded_k8,unconditional_k8_decoded,unconditional_k8_ambient,single_decoded,single_ambient; SENS=decoded_k1,decoded_k4,decoded_k16,decoded_k8_sigma_tight,decoded_k8_sigma_wide,decoded_k8_coarse,decoded_k8_fine,decoded_k8_bands
CAP_HEAD=60; DEADLINE_H=96; mkdir -p "$OUT/logs" "$OUT/decisions"; LOG=$OUT/logs/lane_$LANE.log; CLOG=$OUT/logs/campaign.log; T0=$(date +%s)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
say(){ echo "[campaign2/$LANE $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG" >> "$CLOG"; }
run(){ say "start: $*"; "$@" >> "$LOG" 2>&1; local rc=$?; say "rc=$rc: $*"; return $rc; }
elapsed_h(){ echo $(( ( $(date +%s) - T0 ) / 3600 )); }
before_deadline(){ [ "$(elapsed_h)" -lt "$DEADLINE_H" ]; }
own_card(){ exec 8>"$R/v2_data/.biel_field_gpu_${GPU_UUID}.lock"; flock -w 14400 8 || { say "could not own card $GPU_UUID within 4 h"; return 2; }; if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$GPU_UUID"; then say "card $GPU_UUID busy (another owner)"; flock -u 8; return 2; fi; }
release_card(){ flock -u 8 2>/dev/null; }
with_card(){ local a; for a in 1 2 3; do if own_card; then "$@"; local rc=$?; release_card; [ $rc = 0 ] && return 0; say "attempt $a of: $* rc=$rc"; else say "attempt $a: card not owned"; fi; sleep 90; done; return 1; }
done_chain(){ [ -f "$OUT/fits/$1/status.json" ] && /usr/bin/grep -q fit_complete "$OUT/fits/$1/status.json" && [ -f "$OUT/evaluation/$1/scores.json" ] && [ -f "$OUT/export/$1/api.json" ]; }
cache_done(){ [ -f "$OUT/cache/$1/manifest.json" ] && /usr/bin/grep -q '"status": "complete"' "$OUT/cache/$1/manifest.json"; }
readout_done(){ [ -f "$OUT/readout/$1/evaluation/reproduce.json" ] && [ -f "$OUT/export/readout_$1/api.json" ]; }
chain(){ # chain <variant> <run> [fit args]: fit -> evaluate -> export -> reproduce through the chain driver (its own gate + card lock), 3 attempts
  local v=$1 run=$2; shift 2; local a
  if done_chain "$run"; then say "skip chain $run (complete)"; return 0; fi
  for a in 1 2 3; do say "chain $run ($v) attempt $a"; bash scripts/biel_field/_run_chain_4090_20261014.sh "$OUT" "$v" "$run" production "$@" >> "$OUT/logs/chain_$run.driver.log" 2>&1; local rc=$?; say "chain $run rc=$rc"; [ $rc = 0 ] && return 0; sleep 60; done; return 1
}
codes(){ # codes <campaign root> <run> <cache name>: identity-bound chunk-resumable cache + diagnostics, 3 attempts (transient reader faults resume)
  local camp=$1 run=$2 name=$3
  if cache_done "$name" && [ -f "$OUT/cache/$name/diagnostics.json" ]; then say "skip cache $name (complete)"; return 0; fi
  with_card run $PY -u scripts/biel_field/biel_field.py codes --out "$OUT" --campaign "$camp" --run "$run" --name "$name" --device cuda --workers 6 --depth 8 || return 1
  with_card run $PY -u scripts/biel_field/biel_field.py diagnose --out "$OUT" --name "$name" --device cuda || return 1
}
readout(){ # readout <cache> <protocol> <heads> <out-name>: fit (resumable) -> evaluate -> reproduce -> export, under the card lock
  local cache=$1 prot=$2 heads=$3 name=$4
  if readout_done "$name"; then say "skip readout $name (complete)"; return 0; fi
  with_card run $PY -u scripts/biel_field/biel_field.py readout-fit --out "$OUT" --campaign "$OUT" --cache "$cache" --protocol "$prot" --heads "$heads" --registry "$REG" --out-name "$name" --device cuda --epochs $CAP_HEAD || return 1
  with_card run $PY -u scripts/biel_field/biel_field.py readout-evaluate --out "$OUT" --campaign "$OUT" --out-name "$name" --device cuda || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-reproduce --out "$OUT" --out-name "$name" || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-export --out "$OUT" --out-name "$name" || return 1
}
T0=$(date -d '2026-10-16 19:27:28' +%s)   # the campaign launch: the deadline is measured from it, not from this relaunch
readout_busy(){ [ -f "$OUT/readout/$1/run.lock" ] && ! flock -n "$OUT/readout/$1/run.lock" true; }   # held by another worker (fcntl flock)
lane_4090_readouts(){
  export GPU_UUID=$U4090 CUDA_VISIBLE_DEVICES=$U4090; unset BIEL_FIELD_BUNDLE; cd "$R"
  say "lane 4090 read-outs start (EXTERNAL_1 absent since 12:50; card otherwise idle): fold-adapter region_fold:3 read-outs in reverse order; a run another worker holds is left to it"
  local n name
  for n in dev_joint_regularized_r3 dev_aligned_r3 dev_frozen_v3_heads_r3 dev_geo_detached_r3; do
    before_deadline || { say "deadline reached before $n"; break; }
    name=${n}__region_fold_3
    if readout_done "$name"; then say "skip readout $name (complete)"; continue; fi
    if readout_busy "$name"; then say "readout $name held by another worker; left to it"; continue; fi
    { cache_done "$n" && [ -f "$OUT/cache/$n/diagnostics.json" ]; } || { say "cache $n not complete; $name skipped"; continue; }
    readout $n region_fold:3 $CORE $name || say "readout $name failed"
  done
  say "LANE 4090 READ-OUTS DONE ($(elapsed_h) h)"
}
case ${2:-outer} in
  __inner) lane_4090_readouts ;;
  outer)   [ "$LANE" = 4090 ] || { echo "this driver is the 4090 lane only" >&2; exit 2; }; exec bash scripts/one_off/_gated_run.sh 24 biel-field-campaign2-lane4090r bash "$0" 4090 __inner ;;
esac
