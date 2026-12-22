#!/usr/bin/env bash
# Biel field campaign 2 (user ruling 2026-10-16 evening: launch tonight, both cards to their maximum, the best version within 72-96 h).
# Two serial lanes, one per card, each resumable (completed chains / caches / read-out runs are skipped on rerun, bindings verified):
#   lane 4090 (reads the frozen bundle on EXTERNAL_1): the representation fits outside region fold 3 with an INDEPENDENT stop slice
#     (fold 3 is never used for fitting or stopping) for geo_detached, frozen_v3_heads, aligned and joint_regularized, each followed by its code
#     cache and diagnostics; then, admitted by elapsed time, aligned and joint_regularized at production scale (frozen validation stop set).
#   lane 5090 (GPU-bound read-outs; its two production caches from the verified EXTERNAL_2 copy, chunk-resumable with retries): core heads held
#     in, the three held-out protocols, the sensitivities, and the read-outs of every adapter cache the 4090 lane publishes (region_fold:3 for the
#     fold adapters: the unseen-adapter claim; readout_only for production-scale adapters).
# Every GPU stage owns its card by UUID flock + live busy check; the chains go through the memory gate inside the chain driver; a lane itself is
# admitted once through the gate. Caps are scope decisions: a capped head / fit is reported as capped by its own status. The outer test is never read.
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
lane_4090(){
  export GPU_UUID=$U4090 CUDA_VISIBLE_DEVICES=$U4090; unset BIEL_FIELD_BUNDLE; cd "$R"; [ -f "$OUT/development_folds.npz" ] || cp "$CAMP1/development_folds.npz" "$OUT/development_folds.npz"
  say "lane 4090 start: representation fits outside region fold 3 (independent stop slice), then caches; production-scale guarded fits by admission"
  local v cap; declare -A CAP=([geo_detached]=40 [frozen_v3_heads]=20 [aligned]=40 [joint_regularized]=40)
  for v in geo_detached frozen_v3_heads aligned joint_regularized; do
    before_deadline || { say "deadline reached before $v"; break; }
    chain $v dev_${v}_r3 --recipe "$RECIPE16" --region-fold 3 --fold-stop-share 0.1 --epochs ${CAP[$v]} || { say "chain dev_${v}_r3 failed 3 attempts; continuing with the next variant"; continue; }
    codes "$OUT" dev_${v}_r3 dev_${v}_r3 || say "cache dev_${v}_r3 failed"
  done
  if [ "$(elapsed_h)" -lt 48 ]; then chain aligned prod_aligned --recipe "$RECIPE16" --epochs 44 && codes "$OUT" prod_aligned prod_aligned; else say "production-scale aligned fit not admitted (elapsed $(elapsed_h) h >= 48)"; fi
  if [ "$(elapsed_h)" -lt 66 ]; then chain joint_regularized prod_joint_regularized --recipe "$RECIPE16" --epochs 44 && codes "$OUT" prod_joint_regularized prod_joint_regularized; else say "production-scale joint_regularized fit not admitted (elapsed $(elapsed_h) h >= 66)"; fi
  say "LANE 4090 DONE ($(elapsed_h) h)"
}
lane_5090(){
  export GPU_UUID=$U5090 CUDA_VISIBLE_DEVICES=$U5090 BIEL_FIELD_BUNDLE=$COPY; cd "$R"; [ -f "$OUT/development_folds.npz" ] || cp "$CAMP1/development_folds.npz" "$OUT/development_folds.npz"
  say "lane 5090 start: production caches from the EXTERNAL_2 copy, core read-outs held in and held out, sensitivities, adapter read-outs"
  local c p n
  for c in prod_geo_detached prod_frozen_v3_heads; do codes "$CAMP1" $c $c || { say "cache $c failed; lane cannot continue"; return 1; }; done
  unset BIEL_FIELD_BUNDLE   # read-outs never touch the bundle
  for c in prod_geo_detached prod_frozen_v3_heads; do if before_deadline; then readout $c readout_only $CORE ${c}__readout_only || say "readout ${c}__readout_only failed"; fi; done
  for p in region_fold:3 capture_fold:0 territory_fold:0; do for c in prod_geo_detached prod_frozen_v3_heads; do if before_deadline; then readout $c $p $CORE ${c}__${p//:/_} || say "readout ${c}__${p//:/_} failed"; fi; done; done
  if [ "$(elapsed_h)" -lt 40 ]; then for c in prod_geo_detached prod_frozen_v3_heads; do if before_deadline; then readout $c readout_only $SENS ${c}__readout_only__sensitivities || say "sensitivities $c failed"; fi; done; else say "sensitivities not admitted (elapsed $(elapsed_h) h >= 40)"; fi
  # adapter caches from the 4090 lane, as they appear (fold adapters: region_fold:3 = the unseen-adapter claim; production-scale adapters: readout_only)
  local pending="dev_geo_detached_r3 dev_frozen_v3_heads_r3 dev_aligned_r3 dev_joint_regularized_r3 prod_aligned prod_joint_regularized"
  while before_deadline; do
    local left=""
    for n in $pending; do
      if cache_done "$n" && [ -f "$OUT/cache/$n/diagnostics.json" ]; then
        case $n in dev_*) p=region_fold:3;; *) p=readout_only;; esac
        readout $n $p $CORE ${n}__${p//:/_} || say "readout ${n} failed"
      else left="$left $n"; fi
    done
    pending=$left; [ -z "$pending" ] && break
    if /usr/bin/grep -q "LANE 4090 DONE" "$OUT/logs/lane_4090.log" 2>/dev/null; then say "4090 lane finished; adapter caches never published:$pending"; break; fi
    sleep 300
  done
  say "LANE 5090 DONE ($(elapsed_h) h)"
}
case $LANE in 4090) exec bash scripts/one_off/_gated_run.sh 24 biel-field-campaign2-lane4090 bash -c "$(declare -f say run elapsed_h before_deadline own_card release_card with_card done_chain cache_done readout_done chain codes readout lane_4090); LANE=$LANE; R=$R; PY=$PY; OUT=$OUT; CAMP1=$CAMP1; COPY=$COPY; U4090=$U4090; U5090=$U5090; RECIPE16=$RECIPE16; REG=$REG; CORE=$CORE; SENS=$SENS; CAP_HEAD=$CAP_HEAD; DEADLINE_H=$DEADLINE_H; LOG=$LOG; CLOG=$CLOG; T0=$T0; lane_4090";;
          5090) exec bash scripts/one_off/_gated_run.sh 24 biel-field-campaign2-lane5090 bash -c "$(declare -f say run elapsed_h before_deadline own_card release_card with_card done_chain cache_done readout_done chain codes readout lane_5090); LANE=$LANE; R=$R; PY=$PY; OUT=$OUT; CAMP1=$CAMP1; COPY=$COPY; U4090=$U4090; U5090=$U5090; RECIPE16=$RECIPE16; REG=$REG; CORE=$CORE; SENS=$SENS; CAP_HEAD=$CAP_HEAD; DEADLINE_H=$DEADLINE_H; LOG=$LOG; CLOG=$CLOG; T0=$T0; lane_5090";;
          *) echo "lane must be 4090 or 5090"; exit 2;; esac
