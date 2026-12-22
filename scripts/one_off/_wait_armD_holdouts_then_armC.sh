#!/usr/bin/env bash
# Arm C re-entry (15:19): co-scheduled with arm D's main run on card 0 it halved arm D's epoch pace (76 s -> 162 s) and left 2 GB of
# card memory; arm C now runs on card 1 after arm D's hold-outs have released it (marker HOLDOUTS_RC), beside the expansion-row
# extraction, which is small. Tokens already built; the driver skips them.
R=/home/jubooz/landscape_signatures; RUN=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_native33_biel33_20261001
until [ -f $RUN/HOLDOUTS_RC ]; do sleep 300; done
echo "[armC $(date '+%m-%d %H:%M:%S')] arm D hold-outs ended (rc $(cat $RUN/HOLDOUTS_RC)); arm C starts on card 1" | tee -a $R/v2_data/logs/biel_native33_arms.log
exec env ARMC_CARD=1 bash $R/scripts/one_off/_run_armC.sh
