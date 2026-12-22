#!/usr/bin/env bash
# Experiment 1 on the two cities, second driver (2026-09-30 12:30) after the first was oom-killed at 12:16 while two downstream
# runs and the token-cache build overlapped. Order: shared token cache alone -> Biel (card 1) and Zürich (card 0) in parallel
# through the memory gate -> both transfer directions (downstream per city deferred: city-scale memory). Every stage is resumable.
set -uo pipefail
R=/home/jubooz/landscape_signatures; LOG=$R/v2_data/logs/city_experiments2_20260930.log
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929
PM=$R/graph_pipeline/attention_lane/place_model; PYD=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
say(){ echo "[city-exp2 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
python3 - "$ROOTDIR" <<'PY' || { echo "substrate verification not complete; refusing" | tee -a "$LOG"; exit 2; }
import json,sys; v=json.load(open(sys.argv[1]+'/verify_complete.json')); assert v['complete'] and v['rows_covered']==243517 and v.get('bad_count',0)==0, v
PY
say "=== token cache (alone, 6 workers) ==="
cd "$PM" && PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 $PYD -c "
import dataset as D, json, time; t0=time.time(); rec=D.build('$ROOTDIR', '$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/tokens_scene_graph_cities_U8E8_20260929', log=lambda m: print('[tokens]', m, flush=True)); print('token cache complete', rec['shards'], 'shards', round(time.time()-t0), 's', flush=True)" >> "$LOG" 2>&1 || { say "token cache failed"; exit 1; }
say "=== experiments: Biel (card 1) and Zürich (card 0) ==="
MAIN="full,composition_only,scrambled_train"; OTHER="no_ranges,ranges_1p5_20,ranges_3_45,no_attention,relations_reassigned,attention_reassigned"
( bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-biel bash $R/scripts/one_off/_run_place_exp1_city_20260930.sh biel 1 --variants "$MAIN" --folds 0,1,2 --seeds 20260930,20260931 --epochs 25 --provider-holdout
  bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-biel-other bash $R/scripts/one_off/_run_place_exp1_city_20260930.sh biel 1 --variants "$OTHER" --folds 0,1 --seeds 20260930 --epochs 25 ) &
B=$!
( bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-zurich bash $R/scripts/one_off/_run_place_exp1_city_20260930.sh zurich 0 --variants "$MAIN" --folds 0,1 --seeds 20260930 --epochs 20 ) &
Z=$!
# downstream per city DEFERRED: the instrument's city-scale memory (oom-killed twice on Biel alone, 12:11 and 12:16) needs a column-projected loader first.
wait $B; say "Biel experiment finished"; wait $Z; say "Zürich experiment finished"
bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-transfer-bz bash $R/scripts/one_off/_run_place_exp1_transfer_20260930.sh biel zurich 1 full,composition_only &
bash $R/scripts/one_off/_gated_run.sh 32 place-exp1-transfer-zb bash $R/scripts/one_off/_run_place_exp1_transfer_20260930.sh zurich biel 0 full,composition_only &
wait; say "transfers finished; city experiments complete (downstream per city deferred)"
