#!/usr/bin/env bash
# Bounded real-row verification of the 2026-10-16 engineering generation on the RTX 4090 (certification-sized cohorts; no selection, no production):
#  1. codes cache for the preserved detached and frozen-heads models on 2,048 training + 512 validation rows (seeded), with the size / read-cost
#     estimate; 2. diagnostics; 3. read-out heads (incumbent ambient, decoded, unconditional, single) with an interruption / resume on the first head;
#  4. read-out evaluation, reproduction, export; 5. bounded fits of the guarded variants (aligned, joint_regularized) through the existing chain
#  driver (fit -> evaluate -> export -> reproduce) on 6,000 / 1,500 rows, 3 epochs. Memory gate and per-card lock as the campaign chains.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; OUT=${BIEL_FIELD_OUT:-$R/v2_data/biel_field_engineering_20261016_r3}; CAMP=$R/v2_data/biel_field_campaign_20261015   # r2 (review repairs) by default; the first generation's outputs are preserved
GPU_UUID=${GPU_UUID:-GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310}; export CUDA_VISIBLE_DEVICES=$GPU_UUID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
LOG=$OUT/logs/bounded_4090.log; mkdir -p "$OUT/logs"; say(){ echo "[bounded $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
run(){ say "start: $*"; "$@" >> "$LOG" 2>&1; rc=$?; say "rc=$rc: $*"; return $rc; }
stage(){
  cd "$R"; exec 8>"$R/v2_data/.biel_field_gpu_${GPU_UUID}.lock"; if ! flock -w 7200 8; then say "could not own card $GPU_UUID within 2 h"; return 2; fi
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$GPU_UUID"; then say "card $GPU_UUID busy (another owner); refusing to share it"; return 2; fi
  if [ "${BIEL_FIELD_ONLY_TIMING:-0}" = 1 ]; then timing; return $?; fi
  for RUN in prod_geo_detached prod_frozen_v3_heads; do
    run $PY -u scripts/biel_field/biel_field.py codes --out "$OUT" --campaign "$CAMP" --run $RUN --train-rows 2048 --val-rows 512 --chunk-rows 512 --device cuda --workers 6 --depth 8 || return 1
    run $PY -u scripts/biel_field/biel_field.py diagnose --out "$OUT" --name ${RUN}_bounded --device cuda --sample-rows 1500 || return 1
  done
  NAME=prod_geo_detached_bounded__readout_only; H=incumbent_k8_ambient,decoded_k8,unconditional_k8_decoded,single_decoded
  run $PY -u scripts/biel_field/biel_field.py readout-fit --out "$OUT" --campaign "$CAMP" --cache prod_geo_detached_bounded --protocol readout_only --heads $H --out-name $NAME --device cuda --epochs 6 --stop-after-batches 5 --pair-min-count 5; [ $? = 75 ] || { say "expected interruption (rc 75) did not happen"; return 1; }
  run $PY -u scripts/biel_field/biel_field.py readout-fit --out "$OUT" --campaign "$CAMP" --cache prod_geo_detached_bounded --protocol readout_only --heads $H --out-name $NAME --device cuda --epochs 6 --pair-min-count 5 || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-evaluate --out "$OUT" --campaign "$CAMP" --out-name $NAME --device cuda || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-reproduce --out "$OUT" --out-name $NAME || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-export --out "$OUT" --out-name $NAME || return 1
  NAME2=prod_frozen_v3_heads_bounded__readout_only
  run $PY -u scripts/biel_field/biel_field.py readout-fit --out "$OUT" --campaign "$CAMP" --cache prod_frozen_v3_heads_bounded --protocol readout_only --heads $H --out-name $NAME2 --device cuda --epochs 6 --pair-min-count 5 || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-evaluate --out "$OUT" --campaign "$CAMP" --out-name $NAME2 --device cuda || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-reproduce --out "$OUT" --out-name $NAME2 || return 1
  flock -u 8
  for V in aligned joint_regularized; do
    bash scripts/biel_field/_run_chain_4090_20261014.sh "$OUT" $V bounded_$V bounded --recipe $R/config/biel_field_recipe_20261016.json --epochs 3 >> "$OUT/logs/chain_bounded_$V.driver.log" 2>&1; rc=$?; say "chain bounded_$V rc=$rc"; [ $rc = 0 ] || return 1
  done
  if [ "${BIEL_FIELD_TIMING:-0}" = 1 ]; then timing || return 1; fi
  say "BOUNDED DONE"
}
timing(){   # bounded throughput measurement for the 72 h budget (one 16,384 + 2,048 row cache, five heads, two epochs; no selection); the card lock is already held by stage()
  cd "$R"; T=${BIEL_FIELD_TIMING_NAME:-timing16k}
  run $PY -u scripts/biel_field/biel_field.py codes --out "$OUT" --campaign "$CAMP" --run prod_geo_detached --train-rows 16384 --val-rows 2048 --chunk-rows 2048 --name prod_geo_detached_timing16k --device cuda --workers 6 --depth 8 || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-fit --out "$OUT" --campaign "$CAMP" --cache prod_geo_detached_timing16k --protocol readout_only --heads decoded_k8,decoded_k16,decoded_k8_bands,incumbent_k8_ambient,single_decoded --out-name $T --device cuda --epochs 2 --pair-min-count 5 || return 1
  run $PY -u scripts/biel_field/biel_field.py readout-evaluate --out "$OUT" --campaign "$CAMP" --out-name $T --device cuda || return 1
  say "TIMING DONE ($T)"
}
exec bash scripts/one_off/_gated_run.sh 24 biel-field-bounded-20261016r3 bash -c "$(declare -f say run stage timing); R=$R; PY=$PY; OUT=$OUT; CAMP=$CAMP; LOG=$LOG; GPU_UUID=$GPU_UUID; stage"
