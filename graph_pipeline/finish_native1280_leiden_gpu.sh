#!/usr/bin/env bash
# Finish the LAST native1280 Leiden run on the GPU (cuGraph).
# The k200 snn_jaccard graph already exists; s06_leiden.run() -> leiden_parallel.main()
# detects RAPIDS (rapids_umap env => HAS_GPU=True) and runs the single missing
# k200/snn_jaccard/res1.0/seed0 run via cugraph.leiden, then consolidates the parquet.
# The other 12 grid runs self-skip (no graph reload). Fully detached so a session
# teardown cannot kill it (the prior CPU finish script died exactly that way).
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
ENV=rapids_umap          # RAPIDS env — baukultur_vpr has NO cugraph (silent CPU fallback)
LOG=$PIPE/finish_native1280_leiden_gpu.log
cd "$PIPE" || exit 1
export LANDSCAPE_VARIANT=vith16plus
export REDUCTION_TAG=native1280

echo "=== $(date '+%F %T') START finish_native1280_leiden_gpu (PID $$) ===" >>"$LOG"
echo "=== $(date '+%F %T') s06: GPU Leiden (only k200 res1.0 seed0 computes; rest cached) ===" >>"$LOG"
conda run --no-capture-output -n "$ENV" python s06_leiden.py >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "=== $(date '+%F %T') s06 FAILED rc=$rc ===" >>"$LOG"; exit $rc; fi
echo "=== $(date '+%F %T') s06 DONE — native1280 Leiden grid complete (GPU) ===" >>"$LOG"
echo "=== $(date '+%F %T') ALL DONE ===" >>"$LOG"
