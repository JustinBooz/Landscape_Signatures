#!/bin/bash
cd /home/jubooz/landscape_signatures/graph_pipeline
export REDUCTION_TAG=native1280 LANDSCAPE_VARIANT=vith16plus PYTHONUNBUFFERED=1
ts(){ date '+%H:%M:%S'; }
run(){ local m=$1 th=$2; echo ">>> $m START $(ts)"; OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th conda run -n baukultur_vpr --no-capture-output python -m $m; echo ">>> $m END rc=$? $(ts)"; }
echo "=== RESUME START $(date) pid=$$ ==="
# Lane B (CPU, background): fixed-s12 STL re-run -> s12b -> location-weighted -> FINCH (slow, last)
( run s12_external 8; run s12b_stl_enrichment 8; run s11c_location_weighted 8; run s09b_aux_comparators 14 ) > resume_laneB.log 2>&1 &
LB=$!
# Lane A (GPU+CPU, foreground): HDBSCAN resume -> H0 -> cross-paradigm gate -> clusterability
run s09_hdbscan_aux 8
run s07i_persistent_homology 4
run s07h_cross_paradigm 8
run s07g_clusterability 8
echo ">>> lane A done, waiting on lane B (FINCH) $(ts)"
wait $LB
echo "=== both lanes done -> s14 $(ts) ==="
run s14_final_assembly 8
echo "=== RESUME ALL DONE $(date) ===" ; touch RESUME_DONE.marker
