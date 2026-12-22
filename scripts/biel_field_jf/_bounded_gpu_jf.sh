#!/usr/bin/env bash
# Bounded ENGINEERING card job of the joint visual / geographic field (never a production fit). Admission (the shared convention the
# national lane also uses): read-only occupancy check of the card (no compute process on it), the shared card flock
# v2_data/.biel_field_gpu_<UUID>.lock (one owner per card, held for this process's whole CUDA lifetime, released at exit), and a host-memory
# floor (HOST_MIN_GB, default 40). An unavailable card or low memory REFUSES (exit 2): nothing is pre-empted, stopped or waited out by force.
# Start / end / wall seconds are appended to the workflow's cumulative GPU ledger (no numeric cap; accounting only).
#   bash scripts/biel_field_jf/_bounded_gpu_jf.sh <5090|4090> <label> <cli args ...>
set -u
R=/home/jubooz/landscape_signatures; CARDN=${1:?card}; LABEL=${2:?label}; shift 2; HOST_MIN_GB=${HOST_MIN_GB:-40}
case $CARDN in 5090) CARD=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef;; 4090) CARD=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310;; *) echo "card 5090 | 4090" >&2; exit 2;; esac
LEDGER=$R/v2_data/biel_joint_field_engineering_20261021/gpu_usage.jsonl
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "nvidia-smi probe failed: refused" >&2; exit 2; }
if echo "$apps" | /usr/bin/grep -q "$CARD"; then echo "card $CARDN busy (read-only check): refused" >&2; exit 2; fi
exec 8>"$R/v2_data/.biel_field_gpu_${CARD}.lock"; flock -w 600 8 || { echo "card lock not obtained within 600 s: refused" >&2; exit 2; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader); if echo "$apps" | /usr/bin/grep -q "$CARD"; then echo "card $CARDN busy under the lock: refused" >&2; exit 2; fi
av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$av" -ge "$HOST_MIN_GB" ] || { echo "host memory ${av} GiB < ${HOST_MIN_GB}: refused" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
t0=$(date +%s.%N); s0=$(date -Iseconds)
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -u $R/scripts/biel_field_jf/biel_field_jf.py "$@" --device cuda; rc=$?
t1=$(date +%s.%N); printf '{"label": "%s", "card": "%s", "uuid": "%s", "start": "%s", "end": "%s", "seconds": %.1f, "rc": %d, "host_available_gb_at_start": %d, "args": "%s"}\n' "$LABEL" "$CARDN" "$CARD" "$s0" "$(date -Iseconds)" "$(echo "$t1 - $t0" | bc)" $rc $av "$*" >> $LEDGER
flock -u 8; exit $rc
