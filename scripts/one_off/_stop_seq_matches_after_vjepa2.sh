#!/usr/bin/env bash
# 2026-09-21 20:25: after the user's rulings (19:58 seed 0 only; ~20:20 "b please": AIM stopped unconverged, centred
# rescaled refits of AIM and V-JEPA2 later) the only pairs left in seq-matches need a COOLED AIM, which will not exist,
# so the sequencer would wait forever. Wait for the running 7B x V-JEPA2 match to report, stop seq-matches, then run the
# frequency-decile reading on the converged matches (7B x ViT-L final; 7B x V-JEPA2 PROVISIONAL until the V-JEPA2 refit).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
L=$REPO/v2_data/logs/seq_matches.log
say(){ echo "[seq-match-stop $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
until /usr/bin/grep -qE "7b_v2,vjepa2_v2 rc=0|WARNING: match 7b_v2,vjepa2_v2 rc!=0" "$L"; do sleep 60; done
say "7B x V-JEPA2 reported: $(/usr/bin/grep -E '7b_v2,vjepa2_v2 rc' "$L" | tail -1)"
systemctl --user stop seq-matches.service; say "seq-matches stopped (its remaining pairs need a COOLED AIM; AIM stopped unconverged by the user's ruling)"
( cd graph_pipeline && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python ../scripts/one_off/cross_model_frequency_decile_conv.py ) >> "$L" 2>&1 \
  && say "frequency-decile reading rc=0 (7B x V-JEPA2 PROVISIONAL: V-JEPA2 dictionary to be refit on centred, rescaled inputs)" \
  || say "WARNING: frequency-decile reading rc!=0"
