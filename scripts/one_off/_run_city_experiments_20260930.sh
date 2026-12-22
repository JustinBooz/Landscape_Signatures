#!/usr/bin/env bash
# Experiment 1 on the two cities after the substrate chain (Goal 10; registration 2026-09-30 00:49; bounded experiment only).
# Waits for "chain complete", then: Biel on card 1 and Zürich on card 0 in parallel (each through the memory gate), the
# downstream instrument per city on CPU, then the two transfer directions. Every stage is resumable per run.
set -uo pipefail
R=/home/jubooz/landscape_signatures; LOG=$R/v2_data/logs/city_experiments_20260930.log; CHAIN=$R/v2_data/logs/city_chain_20260929.log
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
say(){ echo "[city-exp $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
until /usr/bin/grep -q "chain complete" "$CHAIN" 2>/dev/null; do sleep 300; done
python3 - "$ROOTDIR" <<'PY' || { echo "substrate verification not complete; refusing" | tee -a "$LOG"; exit 2; }
import json,sys; v=json.load(open(sys.argv[1]+'/verify_complete.json')); assert v['complete'] and v['rows_covered']==243517 and v.get('bad_count',0)==0, v
PY
say "substrate verified; launching Biel (card 1) and Zürich (card 0)"
MAIN="full,composition_only,scrambled_train"; OTHER="no_ranges,ranges_1p5_20,ranges_3_45,no_attention,relations_reassigned,attention_reassigned"
( bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-biel bash $R/scripts/one_off/_run_place_exp1_city_20260930.sh biel 1 --variants "$MAIN" --folds 0,1,2 --seeds 20260930,20260931 --epochs 25 --provider-holdout
  bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-biel-other bash $R/scripts/one_off/_run_place_exp1_city_20260930.sh biel 1 --variants "$OTHER" --folds 0,1 --seeds 20260930 --epochs 25 ) &
B=$!
( bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-zurich bash $R/scripts/one_off/_run_place_exp1_city_20260930.sh zurich 0 --variants "$MAIN" --folds 0,1 --seeds 20260930 --epochs 20 ) &
Z=$!
( export SG_DOWNSTREAM_INPUT=$ROOTDIR SG_DOWNSTREAM_POOL=4 SG_DOWNSTREAM_PART_ROWS=40000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
  for city in biel zurich; do export SG_DOWNSTREAM_CITY=$city SG_DOWNSTREAM_OUT=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/downstream/city_${city}_U8E8_20260929
    bash $R/scripts/one_off/_gated_run.sh 48 downstream-$city /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python $R/graph_pipeline/attention_lane/downstream/run_downstream.py --stage all >> $R/v2_data/logs/attention_downstream_city_$city.log 2>&1; done ) &
D=$!
wait $B; say "Biel experiment finished"; wait $Z; say "Zürich experiment finished"
bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-transfer-bz bash $R/scripts/one_off/_run_place_exp1_transfer_20260930.sh biel zurich 1 full,composition_only &
bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-transfer-zb bash $R/scripts/one_off/_run_place_exp1_transfer_20260930.sh zurich biel 0 full,composition_only &
wait; say "transfers finished"; wait $D; say "downstream per city finished; city experiments complete"
