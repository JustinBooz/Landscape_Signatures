#!/bin/bash
set -e

# Activate conda
eval "$(conda shell.bash hook)"
conda activate baukultur_vpr

export LANDSCAPE_VARIANT=vith16plus
export REDUCTION_TAG=native1280

cd /home/jubooz/landscape_signatures/graph_pipeline

LOG=/home/jubooz/landscape_signatures/graph_pipeline/s05_s06_native1280.log

echo "$(date): Pipeline started (PID $$)" >> "$LOG"

echo "=== Step 5: Graph Construction (k=50, snn_jaccard) ===" >> "$LOG"
python s05_graph.py --k 50 --graph-types snn_jaccard >> "$LOG" 2>&1
echo "--- k50 snn_jaccard DONE ---" >> "$LOG"

echo "=== Step 5: Graph Construction (k=100, all graph types) ===" >> "$LOG"
python s05_graph.py --k 100 >> "$LOG" 2>&1
echo "--- k100 all graphs DONE ---" >> "$LOG"

echo "=== Step 5: Graph Construction (k=200, snn_jaccard) ===" >> "$LOG"
python s05_graph.py --k 200 --graph-types snn_jaccard >> "$LOG" 2>&1
echo "--- k200 snn_jaccard DONE ---" >> "$LOG"

echo "=== Step 5 complete, starting Step 6: Leiden ===" >> "$LOG"
python s06_leiden.py >> "$LOG" 2>&1
echo "--- Leiden DONE ---" >> "$LOG"

echo "=== ALL DONE: Steps 5 and 6 complete for native1280 ===" >> "$LOG"
echo "$(date): Pipeline finished successfully" >> "$LOG"
