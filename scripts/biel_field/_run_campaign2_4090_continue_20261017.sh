#!/usr/bin/env bash
# Biel field campaign 2, lane 4090 continuation (2026-10-17 12:50: EXTERNAL_1, the frozen bundle's disk, disconnected mid prod_aligned epoch 6;
# the lane unit was stopped before it could declare itself done, so the 5090 lane's watch loop still waits for the production-scale caches).
# Same functions, paths, gate, card lock, admission rules and caps as _run_campaign2_20261016.sh (its function block is reproduced verbatim
# below); the ONLY changes: the campaign clock is the original launch (T0 = 2026-10-16 19:27:28, so the 48 h / 66 h admissions and the 96 h
# deadline are unchanged), the finished fold-adapter chains are not revisited (they would be skipped anyway), and the lane refuses to start
# unless the original bundle manifest and the full part targets are visible again on EXTERNAL_1 (the recorded data environment of every fit).
#   bash scripts/biel_field/_run_campaign2_4090_continue_20261017.sh 4090          # outer: enters the memory gate as the original lane did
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
T0=$(date -d '2026-10-16 19:27:28' +%s)   # the campaign launch: admissions and the deadline are measured from it, not from this relaunch
BUNDLE_MANIFEST=/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle/manifest.json
PART_TARGETS=/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/v3_part_targets_full
lane_4090_continue(){
  export GPU_UUID=$U4090 CUDA_VISIBLE_DEVICES=$U4090; unset BIEL_FIELD_BUNDLE; cd "$R"
  [ -f "$BUNDLE_MANIFEST" ] && [ -d "$PART_TARGETS" ] || { say "lane 4090 continuation refused: EXTERNAL_1 bundle manifest or part targets not visible"; exit 2; }
  say "lane 4090 continuation start (EXTERNAL_1 visible again; campaign clock preserved, elapsed $(elapsed_h) h): production-scale guarded fits by the original admission"
  # admission (10-18 00:50, after the disk fault): start a production fit only if its measured cost still fits before the 96 h end
  # (aligned: 38 remaining epochs x 9.5 min + cache ~ 8 h; joint_regularized: 44 epochs + cache ~ 9 h); replaces the fixed 48 h / 66 h marks
  if [ $(( $(elapsed_h) + 8 )) -lt "$DEADLINE_H" ]; then chain aligned prod_aligned --recipe "$RECIPE16" --epochs 44 && codes "$OUT" prod_aligned prod_aligned; else say "production-scale aligned fit not admitted (elapsed $(elapsed_h) h + 8 h would pass the $DEADLINE_H h end)"; fi
  if [ $(( $(elapsed_h) + 9 )) -lt "$DEADLINE_H" ]; then chain joint_regularized prod_joint_regularized --recipe "$RECIPE16" --epochs 44 && codes "$OUT" prod_joint_regularized prod_joint_regularized; else say "production-scale joint_regularized fit not admitted (elapsed $(elapsed_h) h + 9 h would pass the $DEADLINE_H h end)"; fi
  say "LANE 4090 DONE ($(elapsed_h) h)"
}
case ${2:-outer} in
  __inner) lane_4090_continue ;;
  outer)   [ "$LANE" = 4090 ] || { echo "this continuation is the 4090 lane only" >&2; exit 2; }; exec bash scripts/one_off/_gated_run.sh 24 biel-field-campaign2-lane4090 bash "$0" 4090 __inner ;;
esac
