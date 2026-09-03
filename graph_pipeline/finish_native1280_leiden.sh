#!/usr/bin/env bash
# Finish the LAST native1280 Leiden step: build the missing k200 snn_jaccard graph,
# then run the single missing Leiden run (k200, snn_jaccard, res1.0, seed0) and
# re-consolidate. The other 12 grid runs + all k50/k100 graphs already exist and
# self-skip. Proven CPU igraph path (matches the other native1280 runs).
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
ENV=baukultur_vpr
LOG=$REPO/graph_pipeline/finish_native1280_leiden.log
cd "$PIPE" || exit 1
export LANDSCAPE_VARIANT=vith16plus
export REDUCTION_TAG=native1280

echo "=== $(date '+%F %T') START finish_native1280_leiden (PID $$) ===" >>"$LOG"

echo "=== $(date '+%F %T') s05: build k200 snn_jaccard graph (native1280) ===" >>"$LOG"
conda run --no-capture-output -n "$ENV" python s05_graph.py --k 200 --graph-types snn_jaccard >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "=== $(date '+%F %T') s05 FAILED rc=$rc — aborting ===" >>"$LOG"; exit $rc; fi
echo "=== $(date '+%F %T') s05 k200 snn_jaccard DONE ===" >>"$LOG"

echo "=== $(date '+%F %T') s06: Leiden (only the missing k200 run computes; rest cached) ===" >>"$LOG"
conda run --no-capture-output -n "$ENV" python s06_leiden.py >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "=== $(date '+%F %T') s06 FAILED rc=$rc ===" >>"$LOG"; exit $rc; fi
echo "=== $(date '+%F %T') s06 DONE — native1280 Leiden grid complete ===" >>"$LOG"

echo "=== $(date '+%F %T') ALL DONE ===" >>"$LOG"
