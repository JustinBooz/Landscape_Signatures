#!/usr/bin/env bash
# Read-out comparison driver (engineering generation 2026-10-16, revision r2) -- NOT EXECUTED by the engineering handoff. Documents the exact
# commands of the later comparison: full-population code caches for the preserved detached and frozen-heads models, the diagnostics, every
# registered read-out head under every registered protocol, evaluation, reproduction and export. Admission and ownership follow the chain
# driver convention (review R4): the shared memory gate (`scripts/one_off/_gated_run.sh`), the per-card flock by GPU UUID and a live busy-card
# check before any GPU stage; every stage holds its own run-folder worker lock. Resumable and identity-bound. Launch only on the user's word.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; OUT=${BIEL_FIELD_COMPARE_OUT:-$R/v2_data/biel_field_readout_comparison_$(date +%Y%m%d)}; CAMP=$R/v2_data/biel_field_campaign_20261015
REG=$R/config/biel_field_readout_registry_20261016.json; GPU_UUID=${GPU_UUID:-GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310}; export CUDA_VISIBLE_DEVICES=$GPU_UUID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
LOG=$OUT/logs/compare.log; mkdir -p "$OUT/logs"
say(){ echo "[compare $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
run(){ say "start: $*"; "$@" >> "$LOG" 2>&1; rc=$?; say "rc=$rc: $*"; return $rc; }
compare(){
  cd "$R"; exec 8>"$R/v2_data/.biel_field_gpu_${GPU_UUID}.lock"; if ! flock -w 7200 8; then say "could not own card $GPU_UUID within 2 h"; return 2; fi
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$GPU_UUID"; then say "card $GPU_UUID busy (another owner); refusing to share it"; return 2; fi
  HEADS=$($PY -c "import json; print(','.join(h['name'] for h in json.load(open('$REG'))['heads']))")
  for RUN in prod_geo_detached prod_frozen_v3_heads; do
    run $PY -u scripts/biel_field/biel_field.py codes --out "$OUT" --campaign "$CAMP" --run $RUN --device cuda --workers 6 --depth 8 || return 1
    run $PY -u scripts/biel_field/biel_field.py diagnose --out "$OUT" --name $RUN --device cuda || return 1
  done
  for RUN in prod_geo_detached prod_frozen_v3_heads; do
    for PROT in readout_only capture_fold:0 territory_fold:0 region_fold:3; do
      NAME=${RUN}__${PROT//:/_}
      run $PY -u scripts/biel_field/biel_field.py readout-fit --out "$OUT" --campaign "$CAMP" --cache $RUN --protocol $PROT --heads "$HEADS" --registry "$REG" --out-name $NAME --device cuda || return 1
      run $PY -u scripts/biel_field/biel_field.py readout-evaluate --out "$OUT" --campaign "$CAMP" --out-name $NAME --device cuda || return 1
      run $PY -u scripts/biel_field/biel_field.py readout-reproduce --out "$OUT" --out-name $NAME || return 1
      run $PY -u scripts/biel_field/biel_field.py readout-export --out "$OUT" --out-name $NAME || return 1
    done
  done
  say "COMPARISON DONE (selection by guarded.selection_policy(), reported, not applied automatically)"
}
exec bash scripts/one_off/_gated_run.sh 24 biel-field-readout-compare bash -c "$(declare -f say run compare); R=$R; PY=$PY; OUT=$OUT; CAMP=$CAMP; REG=$REG; LOG=$LOG; GPU_UUID=$GPU_UUID; compare"
