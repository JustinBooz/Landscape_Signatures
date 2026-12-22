#!/usr/bin/env bash
# Arm D freeze after the hold-outs (00:12: the post-main driver's freeze ran while the Google hold-out was still running and refused on
# the missing summary, as designed). Waits for HOLDOUTS_RC = 0, then freezes the whole run.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_armD.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
RUN=$PMO/exp2_biel_native33_biel33_20261001; TOK=$OUT/tokens_native_biel33; ROWS=$OUT/matched_rows_30000.txt
say(){ echo "[armD-freeze $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
until [ -f $RUN/HOLDOUTS_RC ] && [ "$(cat $RUN/HOLDOUTS_RC)" = 0 ]; do sleep 120; done
say "hold-outs complete; freezing arm D"; ( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.baseline_freeze --run $RUN --tokens $TOK --rows-file $ROWS >> "$LOG" 2>&1 ); say "freeze rc=$?"
