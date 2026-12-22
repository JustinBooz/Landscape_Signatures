#!/usr/bin/env bash
# Biel native-token dictionary, seed 0, fit to convergence (prereg v2/sae_fit_to_convergence_prereg.md + Amendment 1: 10-epoch
# increments, converged when two consecutive gains < 0.0005 held-out FVU, then cooldown lr/3 and lr/10; the cooled endpoint is
# the dictionary). Waits for the native extraction to finish, builds the fit sample once, then loops. Card 1.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_dict.log
NAME=biel_native33_m32768_k64_s0_conv; od=$OUT/dictionary/$NAME; STOP=0.0005; STEP=10; CEIL=1000; LR=0.001; LR1=0.000333; LR2=0.0001
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONWARNINGS=ignore
say(){ echo "[native33-dict $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fvu(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["eval_fvu_spatial_holdout"])' "$1"; }
lt(){ python3 -c "import sys;sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$1" "$2"; }
sub(){ python3 -c "import sys;print(f'{float(sys.argv[1]) - float(sys.argv[2]):.5f}')" "$1" "$2"; }
lastE(){ ls "$od"/summary_e*[0-9].json 2>/dev/null | sed -E 's/.*_e([0-9]+)\.json/\1/' | sort -n | tail -1; }
fit1(){ local E=$1 lr=$2 attempt; rm -f "$od/summary.json"; for attempt in 1 2 3; do cd $R && $PY graph_pipeline/attention_lane/native33/dictionary_fit.py fit --name $NAME --epochs "$E" --lr "$lr" >>"$LOG" 2>&1 && [ -f "$od/summary.json" ] && return 0; say "fit to $E rc!=0 (attempt $attempt); retry in 120 s"; sleep 120; done; return 1; }
until [ -f $OUT/EXTRACTION_COMPLETE ]; do sleep 120; done
say "native extraction finished"
[ -f $OUT/dictionary/fit_sample_receipt.json ] || { say "fit sample"; cd $R && $PY graph_pipeline/attention_lane/native33/dictionary_fit.py sample >>"$LOG" 2>&1 || { say "ABORT: fit sample failed"; exit 2; }; }
mkdir -p "$od"
while [ ! -f "$od/COOLED" ]; do
  if [ ! -f "$od/CONVERGED" ]; then
    E0=$(lastE); E0=${E0:-0}; E=$((E0 + STEP)); [ $E -le $CEIL ] || { echo "$E0" > "$od/CONVERGED"; say "ceiling: treated as converged at $E0"; continue; }
    say "fit to epoch $E (lr $LR)"; fit1 "$E" "$LR" || { say "ABORT: fit to $E never completed"; exit 4; }
    cp "$od/summary.json" "$od/summary_e${E}.json"; cur=$(fvu "$od/summary_e${E}.json")
    if [ "$E0" -gt 0 ]; then pv=$(fvu "$od/summary_e${E0}.json"); d=$(sub "$pv" "$cur"); pp=$((E0 - STEP)); dprev=""; [ "$pp" -gt 0 ] && [ -f "$od/summary_e${pp}.json" ] && dprev=$(sub "$(fvu "$od/summary_e${pp}.json")" "$pv")
      say "epoch $E FVU $cur (gain $d; previous gain ${dprev:-n/a})"; if lt "$d" "$STOP" && [ -n "$dprev" ] && lt "$dprev" "$STOP"; then echo "$E" > "$od/CONVERGED"; say "CONVERGED at epoch $E"; fi
    else say "epoch $E FVU $cur"; fi
  else
    Ec=$(cat "$od/CONVERGED")
    if [ ! -f "$od/summary_e$((Ec + STEP))_cool1.json" ]; then say "cooldown 1 to epoch $((Ec + STEP)) (lr $LR1)"; fit1 $((Ec + STEP)) $LR1 || exit 4; cp "$od/summary.json" "$od/summary_e$((Ec + STEP))_cool1.json"; say "cool1 FVU $(fvu "$od/summary.json")"
    else say "cooldown 2 to epoch $((Ec + 2 * STEP)) (lr $LR2)"; fit1 $((Ec + 2 * STEP)) $LR2 || exit 4; cp "$od/summary.json" "$od/summary_e$((Ec + 2 * STEP))_cool2.json"; echo "$((Ec + 2 * STEP))" > "$od/COOLED"; say "COOLED at epoch $((Ec + 2 * STEP)); FVU $(fvu "$od/summary.json")"; fi
  fi
done
say "dictionary complete: $od"
