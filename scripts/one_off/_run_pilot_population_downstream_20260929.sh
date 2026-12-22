#!/usr/bin/env bash
# Downstream instrument on the pilot-population generation (Amendment 2). Waits for the extraction unit and a complete
# gallery-scope verification, then runs every downstream stage (CPU, pool of 8 single-threaded workers).
set -uo pipefail
R=/home/jubooz/landscape_signatures; D=$R/graph_pipeline/attention_lane/downstream
IN=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/pilot_population_U8E8_20260929
OUT=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/downstream/pilot_population_U8E8_20260929
LOG=$R/v2_data/logs/attention_downstream_pilot_population.log
say(){ echo "[pilot-downstream $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
while systemctl --user is-active --quiet pilot-population-scene-graphs; do sleep 60; done
python3 - "$IN" <<'PY' || { echo "verification not complete; refusing"; exit 2; }
import json,sys; v=json.load(open(sys.argv[1]+'/verify_complete.json')); assert v['complete'] and v['scope']=='gallery' and v['rows_covered']==1000, v
PY
say "input verified; starting downstream"
export SG_DOWNSTREAM_INPUT=$IN SG_DOWNSTREAM_OUT=$OUT SG_DOWNSTREAM_POOL=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd "$D" && bash $R/scripts/one_off/_gated_run.sh ${SG_DOWNSTREAM_GATE_GB:-48} pilot-downstream /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python run_downstream.py --stage all >> "$LOG" 2>&1; rc=$?
say "downstream rc=$rc"; exit $rc
