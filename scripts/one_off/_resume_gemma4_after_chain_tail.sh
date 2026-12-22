#!/usr/bin/env bash
# Resume the gemma4 square-crop caption lane on the 5090 as soon as `chain-tail-conv` releases the card.
# Why the lane was paused (2026-09-19 09:00, user "Can you run f21 and f22?"): the two stages the F21 and F22
# repairs unblock both need a GPU and neither card had room. The square-crop TERMS stage waits for BOTH families,
# and molmo2 (the 4090 lane, owned by `region-captions-conv`) had ~42.5 h left against gemma4's ~22.2 h — 20.3 h
# of slack — so pausing gemma4 for the chain tail's ~10 h costs the critical path nothing. The lane is resumable:
# `s30_serve_lane.py` writes one jsonl line per caption and skips every uid already in the store.
# This relaunches the lane VERBATIM as it was launched on 2026-09-18 21:47 (same server, port, concurrency).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/chain_tail_conv.log
S=$REPO/v2_data/caption_campaign/targeted/region_crops
say(){ echo "[gemma4-resume $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
w=0
while systemctl --user is-active --quiet chain-tail-conv; do
  [ $((w % 1800)) -eq 0 ] && say "  waiting for chain-tail-conv to finish before the gemma4 lane takes the 5090 back (${w}s)"
  sleep 60; w=$((w + 60))
done
say "chain-tail-conv is $(systemctl --user is-active chain-tail-conv 2>/dev/null); relaunching the gemma4 lane on GPU 0"
if [ -f "$S/TARGETED_CAPTIONS_DONE.marker" ]; then say "captions already marked done — nothing to resume"; exit 0; fi
systemctl --user reset-failed gemma4-region-crops 2>/dev/null
systemd-run --user -p ManagedOOMPreference=avoid --unit gemma4-region-crops --working-directory="$REPO" \
  /usr/bin/bash -c '
S=/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/region_crops; L=/home/jubooz/landscape_signatures/v2_data/logs/targeted_captions_gemma4.log
echo "[gemma4-5090 $(date '"'"'+%m-%d %H:%M:%S'"'"')] serving gemma4 on GPU 0 port 8791 for $S" >> $L
setsid /usr/bin/bash scripts/one_off/_serve_vllm.sh gemma4 0 8791 > $S/.serve_gemma4.out 2>&1 &
for i in $(seq 1 130); do sleep 10; /usr/bin/grep -q HEALTHY $S/.serve_gemma4.out && break; done
/usr/bin/grep -q HEALTHY $S/.serve_gemma4.out || { echo "[gemma4-5090] server not healthy" >> $L; exit 1; }
cd graph_pipeline && env CAPTION_STORE=$S /home/jubooz/anaconda3/envs/vlm_gemma4/bin/python s30_serve_lane.py --model gemma4 --served-model google/gemma-4-12B-it --port 8791 --concurrency 6 >> $L 2>&1
echo "[gemma4-5090 $(date '"'"'+%m-%d %H:%M:%S'"'"')] lane END rc=$?" >> $L' \
  && say "gemma4-region-crops relaunched" || say "ABORT: could not relaunch gemma4-region-crops"
