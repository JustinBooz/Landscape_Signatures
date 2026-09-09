#!/usr/bin/env bash
set -u; cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=v2_data/logs/s36_region_sae.log
export OMP_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID; export S36_TAG="${S36_TAG:-e20}"
say(){ echo "[s36-consensus $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
G=$(for g in 0 1; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); echo "$f $g"; done | sort -rn | head -1 | cut -d' ' -f2)
say "=== consensus atoms (co-firing mutual-best across seeds) on GPU $G ==="
CUDA_VISIBLE_DEVICES=$G $PY scripts/one_off/_s36_consensus_atoms.py >>"$LOG" 2>&1; rc=$?; say "consensus rc=$rc"; exit $rc
