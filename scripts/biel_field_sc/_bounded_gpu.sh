#!/usr/bin/env bash
# Bounded ENGINEERING card job of the shared / campaign generation (never a production fit): read-only occupancy check of the card, the shared
# card flock (one owner per card), the shared memory gate, thread limits; start / end / wall seconds appended to the GPU ledger so the
# aggregate engineering card time is recorded against its 60-minute allowance.
#   bash scripts/biel_field_sc/_bounded_gpu.sh <5090|4090> <label> <cli args ...>
set -u
R=/home/jubooz/landscape_signatures; CARDN=${1:?card}; LABEL=${2:?label}; shift 2
case $CARDN in 5090) CARD=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef;; 4090) CARD=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310;; *) echo "card 5090 | 4090" >&2; exit 2;; esac
LEDGER=$R/v2_data/biel_field_shared_campaign_20261020_r2/certify/gpu_usage.jsonl; mkdir -p $(dirname $LEDGER)
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$CARD"; then echo "card $CARDN busy (read-only check): refused" >&2; exit 2; fi
exec 8>"$R/v2_data/.biel_field_gpu_${CARD}.lock"; flock -w 600 8 || { echo "card lock not obtained" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
t0=$(date +%s.%N); s0=$(date -Iseconds)
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u $R/scripts/biel_field_sc/biel_field_sc.py "$@" --device cuda; rc=$?
t1=$(date +%s.%N); printf '{"label": "%s", "card": "%s", "uuid": "%s", "start": "%s", "end": "%s", "seconds": %.1f, "rc": %d, "args": "%s"}\n' "$LABEL" "$CARDN" "$CARD" "$s0" "$(date -Iseconds)" "$(echo "$t1 - $t0" | bc)" $rc "$*" >> $LEDGER
flock -u 8; exit $rc
