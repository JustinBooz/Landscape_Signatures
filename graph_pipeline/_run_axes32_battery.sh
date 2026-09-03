#!/bin/bash
# T1 drowning test: the full discreteness battery in the 32-axis SIGNAL subspace.
# Chain: build axes32 rep (identity-gated) -> s04 kNN -> s05 snn_jaccard ->
# s06 ref Leiden (rapids GPU) -> s09 HDBSCAN (GPU MST) -> s07i H0 -> s07g
# (sphere + V2 modes) -> comparison report vs native4096.
# COLLISION GUARD: s09/s07g outputs are not tag-suffixed; the registered
# native4096 files are backed up and restored on EXIT no matter what.
# Launch: systemd-run --user --unit=axes32-batt -p ManagedOOMPreference=avoid \
#           bash /home/jubooz/landscape_signatures/graph_pipeline/_run_axes32_battery.sh
set -euo pipefail
cd /home/jubooz/landscape_signatures/graph_pipeline
exec > axes32_battery.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CONDA=/home/jubooz/anaconda3/bin/conda
OUT=/home/jubooz/landscape_signatures/graph_pipeline/outputs
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12

SHARED="hdbscan_pointwise_labels.parquet hdbscan_noise_summary.csv \
hdbscan_vs_leiden_contingency.csv clusterability_report.json \
clusterability_report.md clusterability_report_manifoldnull.json \
clusterability_report_manifoldnull.md"


restore() {
  echo "[axes32] restoring registered native outputs $(date)"
  for f in $SHARED; do
    [ -f "$OUT/$f.native4096.bak" ] && mv -f "$OUT/$f.native4096.bak" "$OUT/$f"
  done
}

echo "[axes32] A: build representation (identity-gated) $(date)"
$PY _build_axes32.py

# GPU-idle waiter (same protocol as _run_s19x_r7.sh): the user's pipeline jobs
# own the card; start only after two consecutive 120s checks with < 2 GB used.
echo "[axes32] waiting for a free GPU $(date)"
ok=0
while [ "$ok" -lt 2 ]; do
  sleep 120
  used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
  [ -z "$used" ] && used=0
  if [ "$used" -lt 2000 ]; then ok=$((ok+1)); else ok=0; fi
  echo "[axes32-waiter] $(date +%H:%M) max-proc-mem=${used}MiB ok=${ok}"
done
echo "[axes32] GPU free — starting $(date)"

echo "[axes32] s04 FAISS kNN k=50/100/200 (GPU) $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 \
  $CONDA run --no-capture-output -n baukultur_vpr python s04_faiss_knn.py

echo "[axes32] s05 snn_jaccard k=100 $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 \
  $CONDA run --no-capture-output -n baukultur_vpr python s05_graph.py --k 100 --graph-types snn_jaccard

echo "[axes32] s06 reference Leiden (rapids GPU) $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 REFERENCE_ONLY=1 \
  $CONDA run --no-capture-output -n rapids_umap python s06_leiden.py

echo "[axes32] shielding registered native outputs $(date)"
for f in $SHARED; do
  [ -f "$OUT/$f" ] && cp -a "$OUT/$f" "$OUT/$f.native4096.bak"
done
trap restore EXIT
for f in $SHARED; do rm -f "$OUT/$f"; done

echo "[axes32] s09 HDBSCAN (GPU MST x3) $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 \
  $CONDA run --no-capture-output -n baukultur_vpr python s09_hdbscan_aux.py

echo "[axes32] s07i H0 persistence $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 \
  $CONDA run --no-capture-output -n baukultur_vpr python -m s07i_persistent_homology

echo "[axes32] s07g clusterability (sphere) $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 \
  $CONDA run --no-capture-output -n baukultur_vpr python -m s07g_clusterability --gap-nulls 2

echo "[axes32] s07g V2 modes readout $(date)"
LANDSCAPE_VARIANT=7b REDUCTION_TAG=axes32 \
  $CONDA run --no-capture-output -n baukultur_vpr python -m s07g_clusterability \
  --gap-nulls 12 --gap-null manifold --gap-readout modes

echo "[axes32] stashing axes32 results under tag-suffixed names $(date)"
mv "$OUT/hdbscan_pointwise_labels.parquet" "$OUT/hdbscan_pointwise_labels_axes32.parquet"
mv "$OUT/hdbscan_noise_summary.csv" "$OUT/hdbscan_noise_summary_axes32.csv"
mv -f "$OUT/hdbscan_vs_leiden_contingency.csv" "$OUT/hdbscan_vs_leiden_contingency_axes32.csv" 2>/dev/null || true
mv "$OUT/clusterability_report.json" "$OUT/clusterability_report_axes32.json"
mv -f "$OUT/clusterability_report.md" "$OUT/clusterability_report_axes32.md" 2>/dev/null || true
mv "$OUT/clusterability_report_manifoldnull.json" "$OUT/clusterability_report_manifoldnull_axes32.json"
mv -f "$OUT/clusterability_report_manifoldnull.md" "$OUT/clusterability_report_manifoldnull_axes32.md" 2>/dev/null || true

trap - EXIT
restore

echo "[axes32] comparison report $(date)"
$PY _axes32_report.py

echo "AXES32_BATTERY_DONE rc=0 $(date)"
