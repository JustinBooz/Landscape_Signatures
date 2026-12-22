#!/usr/bin/env bash
# Arm C re-entry on card 1 after arm D's hold-outs have ENDED SUCCESSFULLY (marker HOLDOUTS_RC = 0; 15:22: the first hold-out process
# died with rc 1 and a marker-only gate would have released card 1 under a failed run). Tokens already built; the driver skips them.
R=/home/jubooz/landscape_signatures; RUN=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_native33_biel33_20261001
until [ -f $RUN/HOLDOUTS_RC ] && [ "$(cat $RUN/HOLDOUTS_RC)" = 0 ]; do sleep 300; done
echo "[armC $(date '+%m-%d %H:%M:%S')] arm D hold-outs ended with rc 0; arm C starts on card 1" | tee -a $R/v2_data/logs/biel_native33_arms.log
exec env ARMC_CARD=1 bash $R/scripts/one_off/_run_armC.sh
