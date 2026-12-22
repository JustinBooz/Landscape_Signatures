#!/usr/bin/env bash
# The last two items the convergence pre-registration (§3) owes, both GPU-heavy, queued LAST
# (user 2026-09-19 23:40: "queue everything that needs to be done just do it").
#   [1] the three remaining SCENE dictionaries fitted to convergence, in the order the prereg names
#       (§2: ViT-L first as the within-family match partner, then AIM and V-JEPA2 as the cross-family partners).
#       All three still sit on the original fixed budgets, 20 epochs for seed 0 and 5 for seeds 1 and 2.
#   [2] the cross-model atom matches, which the prereg gates on "each partner dictionary has converged".
# Gate: runs only once BOTH caption stores are closed and the seed lane's SAM stages have released the cards, so it
# never competes with work that is already in flight. Days of card time; every stage is resumable from checkpoints.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/conv_queue_gpu.log
RC=$REPO/v2_data/caption_campaign/targeted/region_crops; FD=$REPO/v2_data/caption_campaign/targeted/fd_atoms
say(){ echo "[conv-gpu $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_card(){ local need=$1 w=0 g f
  while :; do
    for g in 0 1; do f=$(free_mib "$g"); [ "${f:-0}" -ge "$need" ] && { echo "$g"; return 0; }; done
    [ $((w % 3600)) -eq 0 ] && echo "[conv-gpu $(date '+%m-%d %H:%M:%S')]   waiting for a card with >= ${need} MiB (0:$(free_mib 0) 1:$(free_mib 1)) (${w}s)" >> "$LOG"
    sleep 120; w=$((w + 120))
  done; }
w=0
while [ ! -f "$RC/TARGETED_CAPTIONS_DONE.marker" ] || [ ! -f "$FD/TARGETED_CAPTIONS_DONE.marker" ] \
   || systemctl --user is-active --quiet chain-tail-conv; do
  [ $((w % 3600)) -eq 0 ] && echo "[conv-gpu $(date '+%m-%d %H:%M:%S')]   waiting: region_crops captions $([ -f "$RC/TARGETED_CAPTIONS_DONE.marker" ] && echo done || echo pending), fd_atoms $([ -f "$FD/TARGETED_CAPTIONS_DONE.marker" ] && echo done || echo pending), seed lane $(systemctl --user is-active chain-tail-conv) (${w}s)" >> "$LOG"
  sleep 300; w=$((w + 300))
done
say "=== both caption stores closed and the seed lane has released the cards ==="
for V in vitl_v2 aim_v2 vjepa2_v2; do
  case $V in vitl_v2) NT=native1024; OD=outputs_v2_vitl;; aim_v2) NT=native4096; OD=outputs_v2_aim;; vjepa2_v2) NT=native1664; OD=outputs_v2_vjepa2;; esac
  M=$REPO/graph_pipeline/$OD/interrogation/sae_${NT}conv_m32768_k64_COOLED
  if [ -f "$M" ]; then say "[1] $V already cooled at e$(cat "$M") — skip"; continue; fi
  G=$(wait_card 20000); say "[1] $V → convergence on GPU $G (tag ${NT}conv)"
  env VARIANT=$V FIT_GPU=$G /usr/bin/bash scripts/one_off/_run_sae_scene_conv.sh >>"$LOG" 2>&1 \
    && say "[1] $V cooled" || say "WARNING: $V convergence rc!=0 — the queue continues"
done
say "=== [2] cross-model atom matches on the converged dictionaries ==="
for PAIR in "7b_v2,vitl_v2" "7b_v2,aim_v2" "7b_v2,vjepa2_v2" "aim_v2,vjepa2_v2"; do
  N=$(echo "$PAIR" | tr ',' '-')
  say "[2] match $PAIR"
  /usr/bin/bash scripts/one_off/_gated_run.sh 30 "match-$N" env CUDA_VISIBLE_DEVICES= nice -n 10 \
    $PY -m interrogation.sae match --variants "$PAIR" --dict-size 32768 --k 64 --n-perm 500 >>"$LOG" 2>&1 \
    && say "[2] $PAIR rc=0" || say "WARNING: match $PAIR rc!=0"
done
say "=== GPU QUEUE DONE — the Element Atlas is the only prereg item left and runs last, on the user's word ==="
