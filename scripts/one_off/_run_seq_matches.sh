#!/usr/bin/env bash
# Cross-backbone atom matches on the CONVERGED scene dictionaries (prereg §3: "the cross-model matches once each partner
# dictionary has converged"), via sae_match_conv_run.py (F28: the module ignores --tag and reads only the untagged
# pre-convergence fits). Revised 2026-09-21 18:05: ANY pair runs as soon as both partners' seed-0 fits are COOLED, instead
# of strictly in list order, so 7B x V-JEPA2 no longer waits behind the AIM fit. A pair counts as done only when its
# output is NEWER than both partners' COOLED markers (the pre-convergence match files use the same names and must be redone).
# CPU, through the memory gate, one pair at a time.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/seq_matches.log
G=$REPO/graph_pipeline
say(){ echo "[seq-match $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
stem(){ case $1 in 7b_v2) echo $G/outputs_v2_7b/interrogation/sae_native4096conv_m32768_k64;; aim_v2) echo $G/outputs_v2_aim/interrogation/sae_native4096conv_m32768_k64;;
        vjepa2_v2) echo $G/outputs_v2_vjepa2/interrogation/sae_native1664conv_m32768_k64;; vitl_v2) echo $G/outputs_v2_vitl/interrogation/sae_native1024conv_m32768_k64;; esac; }
odir(){ case $1 in 7b_v2) echo $G/outputs_v2_7b/interrogation;; aim_v2) echo $G/outputs_v2_aim/interrogation;; vjepa2_v2) echo $G/outputs_v2_vjepa2/interrogation;; vitl_v2) echo $G/outputs_v2_vitl/interrogation;; esac; }
cooled(){ [ -f "$(stem $1)_COOLED" ] && [ -s "$(stem $1)_codes.npz" ]; }
done_pair(){ local a=$1 b=$2 o; o=$(odir $a)/sae_crossmodel_match_${a}_${b}.json
  [ -s "$o" ] && [ "$o" -nt "$(stem $a)_COOLED" ] && [ "$o" -nt "$(stem $b)_COOLED" ]; }
PAIRS="7b_v2,vitl_v2 7b_v2,aim_v2 7b_v2,vjepa2_v2 aim_v2,vjepa2_v2"
w=0
while :; do
  left=0; ran=0
  for P in $PAIRS; do
    A=${P%,*}; B=${P#*,}
    done_pair $A $B && continue
    left=$((left+1))
    if cooled $A && cooled $B; then
      say "=== match $P (both cooled) ==="
      ( cd graph_pipeline && /usr/bin/bash ../scripts/one_off/_gated_run.sh 30 "match-conv-${A}-${B}" \
          env CUDA_VISIBLE_DEVICES= nice -n 10 $PY ../scripts/one_off/sae_match_conv_run.py "$P" --n-perm 500 ) >>"$LOG" 2>&1 \
        && say "$P rc=0" || say "WARNING: match $P rc!=0"
      ran=1; break
    fi
  done
  [ $left -eq 0 ] && break
  if [ $ran -eq 0 ]; then
    [ $((w % 3600)) -eq 0 ] && echo "[seq-match $(date '+%m-%d %H:%M:%S')]   waiting: $(for P in $PAIRS; do A=${P%,*}; B=${P#*,}; done_pair $A $B && s=done || { cooled $A && cooled $B && s=ready || s=fitting; }; printf '%s=%s ' $P $s; done)(${w}s)" >> "$LOG"
    sleep 300; w=$((w + 300))
  fi
done
say "=== SEQ-MATCHES DONE: all four converged pairs matched ==="
