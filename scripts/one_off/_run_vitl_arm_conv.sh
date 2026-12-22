#!/usr/bin/env bash
# F25 repair: the ViT-L regional arm on the CONVERGED region dictionary, then the s39h naming join.
# Held until EXTERNAL_3 was usable again (F27; rebooted 2026-09-21 11:17, remounted at its proper path 11:40) and the
# DISK_1 link into the region codes was readable (it was a FUSE-era Interix symlink the kernel ntfs3 driver shows as a
# 184-byte regular file; replaced 11:44 with a native symlink, original kept as codes.interix_ntfs3g_2026-09-17).
# The arm's output folder already carries `.config_lattice8_vitl_m32768_k64_s0_conv`, so its wipe rule does not fire
# again, and the pool resumes from the per-shard parts already written. Single-threaded BLAS as the arm requires.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/vitl_arm_conv.log
OUT=$REPO/graph_pipeline/outputs_v2_vitl/regional_atoms
say(){ echo "[vitl-arm $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
[ -f "$OUT/.config_lattice8_vitl_m32768_k64_s0_conv" ] || { say "ABORT: config marker absent — the wipe rule would fire; refusing"; exit 2; }
say "=== [1] ViT-L regional arm (conv): pool -> units -> fields -> s39 all ==="
env S39_CONFIG=lattice8_vitl_m32768_k64_s0_conv S39_OUT=$OUT /usr/bin/bash scripts/one_off/_run_s39_vitl_e20.sh >>"$LOG" 2>&1; rc=$?
say "arm rc=$rc; membership $([ -s $OUT/membership.parquet ] && date -r $OUT/membership.parquet '+%m-%d %H:%M' || echo ABSENT)"
[ $rc -eq 0 ] && [ -s "$OUT/membership.parquet" ] || { say "ABORT: the arm did not produce membership.parquet — s39h NOT run"; exit 3; }
say "=== [2] s39h naming join (converged channel B, read by rank only) ==="
env S36_TAG=conv CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s39h_vitl_naming.py >>"$LOG" 2>&1 && say "s39h rc=0" || say "WARNING: s39h rc!=0"
say "=== VITL ARM DONE ==="
