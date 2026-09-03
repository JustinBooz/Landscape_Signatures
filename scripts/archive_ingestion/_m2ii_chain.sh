#!/usr/bin/bash
# M2(ii) chain v2: rc-GATED stages (the first version marched past a failed
# kNN — caught by monitor; s07i refused cleanly). kNN on the 5090 (32 GB;
# s04 is sharded+checkpointed, safe to resume if watchdog-killed).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
D=$GP/outputs_synthetic/seq_collapsed_7b
LOG=$R/v2_data/logs/m2ii_chain.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say() { echo "[m2ii-chain $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== chain v2 (rc-gated, 5090) ==="
env LANDSCAPE_VARIANT=synthetic SYNTH_OUT=$D SYNTH_DIM=4096 REDUCTION_TAG=native4096 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s04_faiss_knn.py" >> "$LOG" 2>&1
rc=$?; say "kNN rc=$rc"
if [ $rc -ne 0 ]; then say "ABORT: kNN failed"; exit 1; fi
[ -f "$D/neighbors_k50_native4096.npy" ] || { say "ABORT: kNN artifact missing"; exit 1; }
env LANDSCAPE_VARIANT=synthetic SYNTH_OUT=$D SYNTH_DIM=4096 REDUCTION_TAG=native4096 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  "$PY" "$GP/s07i_persistent_homology.py" >> "$LOG" 2>&1
rc=$?; say "H0 rc=$rc"
[ -f "$D/persistent_homology_native4096.json" ] || { say "ABORT: H0 artifact missing"; exit 1; }
say "=== chain v2 done ==="
