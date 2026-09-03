#!/usr/bin/bash
# _s06_7b_driver.sh — run v2 7B Leiden (s06, GPU cuGraph in rapids_umap) on the first free GPU.
# Sequential, artifact-gated (house pattern — no unit-lifetime gates):
#   gate 1: the 4090 frees when v2-s19-nullv2 writes its report artifact (sole 4090 tenant).
#   fallback: if s06 fails on the 4090 (1.22B-edge graph may exceed 24 GB), wait for AIM's
#             final kNN artifact (5090 free) and rerun there. Step 6 is checkpoint-resumable.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
LOG=$R/v2_data/logs/s06_7b.log
RAPIDS_PY=/home/jubooz/anaconda3/envs/rapids_umap/bin/python
NULLV2=$GP/outputs/ws1_report_nullv2.json
AIM_DONE=$GP/outputs_v2_aim/neighbors_k200_native4096.npy

until [ -s "$NULLV2" ]; do sleep 120; done
echo "[driver] $(date -Is) 4090 free (s19 nullv2 report present) — s06 on GPU1" >> "$LOG"
cd "$GP" || exit 1
if CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
   "$RAPIDS_PY" run_pipeline.py --only 6 >> "$LOG" 2>&1; then
  echo "[driver] $(date -Is) s06 COMPLETE on 4090" >> "$LOG"
  exit 0
fi
echo "[driver] $(date -Is) s06 FAILED on 4090 — waiting for AIM final artifact (5090)" >> "$LOG"
until [ -s "$AIM_DONE" ]; do sleep 300; done
echo "[driver] $(date -Is) 5090 free — s06 on GPU0 (resumes from checkpoints)" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$RAPIDS_PY" run_pipeline.py --only 6 >> "$LOG" 2>&1
rc=$?
echo "[driver] $(date -Is) s06 exit rc=$rc on 5090" >> "$LOG"
exit $rc
