#!/usr/bin/env bash
# Arm C on card 0 as soon as arm D's main run has written its summary (MAIN_RC = 0), instead of waiting for card 1 after the hold-outs
# (user 2026-10-01 21:25: "rewire the waiter"). Arm D's post-main stages run on CPU beside it. Tokens already built; the driver skips them.
R=/home/jubooz/landscape_signatures; RUN=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_native33_biel33_20261001
until [ -f $RUN/MAIN_RC ] && [ "$(cat $RUN/MAIN_RC)" = 0 ]; do sleep 120; done
echo "[armC $(date '+%m-%d %H:%M:%S')] arm D main run complete (rc 0); arm C starts on card 0" | tee -a $R/v2_data/logs/biel_native33_arms.log
exec env ARMC_CARD=0 bash $R/scripts/one_off/_run_armC.sh
