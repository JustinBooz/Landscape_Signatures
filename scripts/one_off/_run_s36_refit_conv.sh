#!/usr/bin/env bash
# Region SAE fit TO CONVERGENCE — Amendment 5 + convergence Amendment 1 (user 2026-09-16 17:15 "Sounds good. Do that."):
# resume each seed from its checkpoint (tag `conv`) in 10-epoch increments; a seed is CONVERGED when TWO CONSECUTIVE
# increments each gain < 0.0005 held-out FVU (patience 2); then a learning-rate COOLDOWN: 10 epochs at lr/3, then 10 at
# lr/10 (the trainer re-reads the rate on resume; the certified module is untouched). When all three seeds are cooled,
# the chain runs on seed 0: seed-cos diag -> corpus re-score (EXTERNAL_3) -> panel -> link -> consensus -> s37 reg. 3.
# Per-seed fits use `--only <config>`. Never edit while running. Restart-safe: every state is read from the files.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s36_region_sae_conv.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S36_TAG=conv
export SAE_NULL_JOBS=${SAE_NULL_JOBS:-3}
GPU=${FIT_GPU:-1}; STOP_DELTA=0.0005; STEP=10; CEIL=1000; LR=0.001; LR1=0.000333; LR2=0.0001
say(){ echo "[s36-conv $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
base=outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64
fvu(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["eval_fvu_spatial_holdout"])' "$1"; }
ckpt_ep(){ /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -c 'import torch,sys;print(torch.load(sys.argv[1],map_location="cpu",weights_only=False)["epoch"])' "$1"; }   # F18: cooldown starts from where the checkpoint actually is
lt(){ python3 -c "import sys;sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$1" "$2"; }
sub(){ python3 -c "import sys;print(f'{float(sys.argv[1]) - float(sys.argv[2]):.5f}')" "$1" "$2"; }
lastE(){ ls "$1"/summary_e*[0-9].json 2>/dev/null | sed -E 's/.*_e([0-9]+)\.json/\1/' | sort -n | tail -1; }
fit1(){ # od name epochs lr -> rc
  local od=$1 name=$2 E=$3 lr=$4 attempt
  rm -f "$od/summary.json"
  for attempt in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$GPU $PY s36_region_sae.py fit --only "$name" --epochs "$E" --lr "$lr" >>"$LOG" 2>&1 && [ -f "$od/summary.json" ] && return 0
    say "  $name: fit to $E rc!=0 (attempt $attempt) — retry in 120 s"; sleep 120
  done; return 1; }
for s in 0 1 2; do od=${base}_s${s}_conv; [ -f "$od/ckpt.pt" ] || { say "ABORT: no checkpoint for seed $s"; exit 2; }; done
say "=== battery ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py battery >>"$LOG" 2>&1 || { say "ABORT: battery FAIL"; exit 2; }
# --- convergence with patience 2, then cooldown, per seed (sequential on one card)
while :; do
  todo=0
  for s in 0 1 2; do
    od=${base}_s${s}_conv; name=lattice8_vitl_m32768_k64_s${s}_conv
    [ -f "$od/COOLED" ] && continue
    todo=1
    if [ ! -f "$od/CONVERGED" ]; then
      E0=$(lastE "$od"); E=$((E0 + STEP)); [ $E -le $CEIL ] || { echo "$E0" > "$od/CONVERGED"; say "seed $s: ceiling — treated as converged at $E0"; continue; }
      say "seed $s: fit to epoch $E (constant lr $LR)"
      fit1 "$od" "$name" "$E" "$LR" || { say "ABORT: seed $s fit to $E never completed"; exit 4; }
      cp "$od/summary.json" "$od/summary_e${E}.json"
      cur=$(fvu "$od/summary_e${E}.json"); pv=$(fvu "$od/summary_e${E0}.json"); d=$(sub "$pv" "$cur")
      pp=$((E0 - STEP)); dprev=""; [ -f "$od/summary_e${pp}.json" ] && dprev=$(sub "$(fvu "$od/summary_e${pp}.json")" "$pv")
      say "seed $s: epoch $E FVU $cur (gain $d; previous gain ${dprev:-n/a})"
      if lt "$d" "$STOP_DELTA" && [ -n "$dprev" ] && lt "$dprev" "$STOP_DELTA"; then echo "$E" > "$od/CONVERGED"; say "seed $s: CONVERGED at epoch $E (two consecutive gains < $STOP_DELTA)"; fi
    else
      Ec=$(cat "$od/CONVERGED"); Ek=$(ckpt_ep "$od/ckpt.pt"); [ "$Ek" -gt "$Ec" ] && Ec=$Ek
      if [ ! -f "$od/summary_e$((Ec + STEP))_cool1.json" ]; then
        say "seed $s: cooldown 1 — epochs $Ec → $((Ec + STEP)) at lr $LR1"
        fit1 "$od" "$name" "$((Ec + STEP))" "$LR1" || { say "ABORT: seed $s cooldown 1"; exit 5; }
        cp "$od/summary.json" "$od/summary_e$((Ec + STEP))_cool1.json"; say "seed $s: cooldown 1 FVU $(fvu "$od/summary.json")"
      fi
      say "seed $s: cooldown 2 — epochs $((Ec + STEP)) → $((Ec + 2 * STEP)) at lr $LR2"
      fit1 "$od" "$name" "$((Ec + 2 * STEP))" "$LR2" || { say "ABORT: seed $s cooldown 2"; exit 5; }
      cp "$od/summary.json" "$od/summary_e$((Ec + 2 * STEP))_cool2.json"; echo "$((Ec + 2 * STEP))" > "$od/COOLED"
      say "seed $s: COOLED at epoch $((Ec + 2 * STEP)) — final FVU $(fvu "$od/summary.json") (summary.json = final)"
    fi
  done
  [ $todo -eq 0 ] && break
done
say "=== all seeds converged + cooled: $(for s in 0 1 2; do echo -n "s$s@e$(cat ${base}_s${s}_conv/COOLED) "; done)==="
say "=== seed-cos diag (conv) ==="; (cd .. && S36_TAG=conv $PY scripts/one_off/_s36_seed_cos_diag.py >>"$LOG" 2>&1) || say "seed-cos diag failed (non-fatal)"
stage(){ local name=$1; shift; for attempt in 1 2 3 4 5 6; do say "=== $name on GPU $GPU (attempt $attempt) ==="; CUDA_VISIBLE_DEVICES=$GPU $PY s36_region_sae.py "$@" >>"$LOG" 2>&1 && return 0; say "  $name rc=$? — retry in 120 s"; sleep 120; done; say "ABORT: $name"; exit 6; }
if python3 -c "import json,sys; sys.exit(0 if json.load(open('${base}_s0_conv/score_meta.json')).get('complete') else 1)" 2>/dev/null; then say "corpus codes complete — skip"; else stage score score --root /media/jubooz/EXTERNAL_3/v2_patch_vitl; fi
say "=== panel ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py panel >>"$LOG" 2>&1 || { say "ABORT: panel"; exit 7; }
say "=== link ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py link >>"$LOG" 2>&1 || { say "ABORT: link"; exit 8; }
cd /home/jubooz/landscape_signatures
say "=== consensus atoms (conv) ==="; S36_TAG=conv /usr/bin/bash scripts/one_off/_run_s36_consensus.sh || say "consensus failed (non-fatal, rerunnable)"
systemctl --user reset-failed s37-region-terms 2>/dev/null
systemd-run --user -p ManagedOOMPreference=avoid --setenv=S36_TAG=conv --unit s37-region-terms --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh && say "launched s37-region-terms (conv, gate 40G)"
say "=== ALL DONE (conv) ==="
