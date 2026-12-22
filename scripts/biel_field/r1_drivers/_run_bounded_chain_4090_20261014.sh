#!/usr/bin/env bash
# Biel field, handoff 2026-10-14: the bounded real-row engineering chain on the RTX 4090 (card 1, PCI order) through the memory gate.
# Engineering cohort only (6,000 training / 1,500 validation rows, 4 epochs, 3 density-refit epochs): resource measurement and a full
# exercise of fit -> evaluate -> export -> reproduce on real rows, plus the matched frozen-v3-heads control and the final-code benchmark.
# This is NOT the production fit and NOT a model-selection campaign; nothing here produces a result.
R=/home/jubooz/landscape_signatures; OUT=$R/v2_data/biel_field_engineering_20261014; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$OUT/logs/bounded_chain.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
say(){ echo "[chain $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
run(){ say "start: $*"; "$@" >> "$LOG" 2>&1; rc=$?; say "rc=$rc: $*"; return $rc; }
chain(){
  cd $R
  run $PY -u scripts/biel_field/biel_field.py fit --variant joint --run bounded_joint --device cuda --workers 6 --depth 8 --max-train-rows 6000 --val-limit 1500 --epochs 4 --checkpoint-seconds 120 || return 1
  run $PY -u scripts/biel_field/biel_field.py evaluate --run bounded_joint --device cuda --workers 6 --depth 8 --rows 1500 --train-rows 3000 || return 1
  run $PY -u scripts/biel_field/biel_field.py export --run bounded_joint || return 1
  run $PY -u scripts/biel_field/biel_field.py reproduce --run bounded_joint || return 1
  run $PY -u scripts/biel_field/biel_field.py fit --variant frozen_v3_heads --run bounded_frozen_v3_heads --device cuda --workers 6 --depth 8 --max-train-rows 6000 --val-limit 1500 --epochs 4 --checkpoint-seconds 120 || return 1
  run $PY -u scripts/biel_field/biel_field.py evaluate --run bounded_frozen_v3_heads --device cuda --workers 6 --depth 8 --rows 1500 --train-rows 3000 || return 1
  run $PY -u scripts/biel_field/biel_field.py benchmark --device cuda --workers 6 --depth 8 --batches 60 || return 1
  say "BOUNDED CHAIN DONE"
}
exec bash scripts/one_off/_gated_run.sh 24 biel-field-bounded-chain bash -c "$(declare -f say run chain); R=$R; OUT=$OUT; PY=$PY; LOG=$LOG; chain"
