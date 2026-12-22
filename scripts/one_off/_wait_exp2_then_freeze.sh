#!/usr/bin/env bash
# When the 8 x 8 experiment-2 unit (main + three hold-outs) ends, freeze the corrected baseline (identities, partitions, masks,
# checkpoints, code shas) and run the pattern stage on the two remaining hold-outs; card 1 for the patterns.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; LOG=$R/v2_data/logs/place_exp2_biel.log
until ! systemctl --user is-active --quiet place-exp2-biel5; do sleep 120; done
echo "[freeze $(date '+%m-%d %H:%M:%S')] experiment-2 unit ended; pattern stage on the remaining hold-outs, then the baseline freeze" >> "$LOG"
bash $R/scripts/one_off/_run_place_exp2_patterns_20260930.sh 1
cd $PM && PYTHONWARNINGS=ignore /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m eval2.baseline_freeze --run $R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_U8E8_20260930 >> "$LOG" 2>&1; rc=$?
echo "[freeze $(date '+%m-%d %H:%M:%S')] baseline freeze rc=$rc" >> "$LOG"
