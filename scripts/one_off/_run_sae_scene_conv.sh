#!/usr/bin/env bash
# Scene (CLS) dictionary fit TO CONVERGENCE — v2/sae_fit_to_convergence_prereg.md + convergence Amendment 1 (user
# 2026-09-16 17:15 "Sounds good. Do that."): resume the primary dictionary (m 32768 / k 64, matryoshka, batch 1024,
# lr 1e-3, 5-km block hold-out) from its checkpoints under the tag `<native>conv`, one seed per unit (SEEDS env), in
# 5-epoch increments; a seed is CONVERGED when TWO CONSECUTIVE increments each gain < 0.0005 held-out FVU (patience 2);
# then a learning-rate COOLDOWN: 5 epochs at lr/3, then 5 at lr/10. The seed-0 unit encodes the corpus at the cooled
# endpoint (--no-codes on every other call). VARIANT env selects the backbone. Never edit while running; restart-safe.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
VARIANT=${VARIANT:-7b_v2}; GPU=${FIT_GPU:-0}; STEP=${STEP:-5}; CEIL=1000; STOP_DELTA=0.0005; SEEDS=${SEEDS:-"0 1 2"}
LR=0.001; LR1=0.000333; LR2=0.0001
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LANDSCAPE_VARIANT=$VARIANT
case $VARIANT in 7b_v2) NT=native4096; OD=outputs_v2_7b;; aim_v2) NT=native4096; OD=outputs_v2_aim;; vjepa2_v2) NT=native1664; OD=outputs_v2_vjepa2;; vitl_v2) NT=native1024; OD=outputs_v2_vitl;; *) echo "unknown variant"; exit 1;; esac
TAG=${NT}conv; LOG=$REPO/v2_data/logs/sae_scene_conv_${VARIANT}.log
say(){ echo "[sae-conv $VARIANT $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fvu(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["eval_fvu_spatial_holdout"])' "$1"; }
ep(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["epochs_done"])' "$1"; }
ckpt_ep(){ $PY -c 'import torch,sys;print(torch.load(sys.argv[1],map_location="cpu",weights_only=False)["epoch"])' "$1"; }   # F18: cooldown starts from where the checkpoint actually is
lt(){ python3 -c "import sys;sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$1" "$2"; }
sub(){ python3 -c "import sys;print(f'{float(sys.argv[1]) - float(sys.argv[2]):.5f}')" "$1" "$2"; }
lastE(){ ls "$1"_summary_e*[0-9].json 2>/dev/null | sed -E 's/.*_e([0-9]+)\.json/\1/' | sort -n | tail -1; }
D=$OD/interrogation; src=$D/sae_${NT}_m32768_k64; dst=$D/sae_${TAG}_m32768_k64
fit1(){ # stem seed epochs lr [encode] -> rc
  local st=$1 s=$2 E=$3 lr=$4 enc=${5:-}; local extra="--no-codes"; [ "$enc" = encode ] && extra=""; local attempt
  for attempt in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$GPU $PY -m interrogation.sae fit --variant $VARIANT --tag $TAG --dict-size 32768 --k 64 --epochs "$E" --batch 1024 --lr "$lr" --matryoshka --seed "$s" --device cuda $extra >>"$LOG" 2>&1 && return 0
    say "  seed $s: fit to $E rc!=0 (attempt $attempt) — retry in 120 s"; sleep 120
  done; return 1; }
for s in $SEEDS; do
  sfx=""; [ $s -ne 0 ] && sfx="_seed$s"
  if [ ! -f "${dst}${sfx}_ckpt.pt" ]; then
    [ -f "${src}${sfx}_ckpt.pt" ] || { say "ABORT: no checkpoint ${src}${sfx}_ckpt.pt"; exit 2; }
    cp "${src}${sfx}_ckpt.pt" "${dst}${sfx}_ckpt.pt"; e0=$(ep "${src}${sfx}_summary.json"); cp "${src}${sfx}_summary.json" "${dst}${sfx}_summary_e${e0}.json"
    say "seed $s: resumes from the registered fit at epoch $e0"
  fi
done
say "=== fit to convergence: variant $VARIANT tag $TAG seeds [$SEEDS] on GPU $GPU, step $STEP, patience 2, stop gain < $STOP_DELTA, cooldown $LR1 / $LR2 ==="
for s in $SEEDS; do
  sfx=""; [ $s -ne 0 ] && sfx="_seed$s"; st=${dst}${sfx}
  while [ ! -f "${st}_CONVERGED" ]; do
    E0=$(lastE "$st"); E=$((E0 + STEP)); [ $E -le $CEIL ] || { echo "$E0" > "${st}_CONVERGED"; say "seed $s: ceiling — treated as converged at $E0"; break; }
    say "seed $s: fit to epoch $E (constant lr $LR)"
    fit1 "$st" "$s" "$E" "$LR" || { say "ABORT: seed $s fit to epoch $E never completed"; exit 4; }
    cp "${st}_summary.json" "${st}_summary_e${E}.json"
    cur=$(fvu "${st}_summary_e${E}.json"); pv=$(fvu "${st}_summary_e${E0}.json"); d=$(sub "$pv" "$cur")
    pp=$((E0 - STEP)); dprev=""; [ -f "${st}_summary_e${pp}.json" ] && dprev=$(sub "$(fvu "${st}_summary_e${pp}.json")" "$pv")
    say "seed $s: epoch $E FVU $cur (gain $d; previous gain ${dprev:-n/a})"
    if lt "$d" "$STOP_DELTA" && [ -n "$dprev" ] && lt "$dprev" "$STOP_DELTA"; then echo "$E" > "${st}_CONVERGED"; say "seed $s: CONVERGED at epoch $E (two consecutive gains < $STOP_DELTA)"; fi
  done
  Ec=$(cat "${st}_CONVERGED"); Ek=$(ckpt_ep "${st}_ckpt.pt"); [ "$Ek" -gt "$Ec" ] && Ec=$Ek
  if [ ! -f "${st}_COOLED" ]; then
    if [ ! -f "${st}_summary_e$((Ec + STEP))_cool1.json" ]; then
      say "seed $s: cooldown 1 — epochs $Ec → $((Ec + STEP)) at lr $LR1"
      fit1 "$st" "$s" "$((Ec + STEP))" "$LR1" || { say "ABORT: seed $s cooldown 1"; exit 5; }
      cp "${st}_summary.json" "${st}_summary_e$((Ec + STEP))_cool1.json"; say "seed $s: cooldown 1 FVU $(fvu "${st}_summary.json")"
    fi
    enc=""; [ $s -eq 0 ] && enc=encode
    say "seed $s: cooldown 2 — epochs $((Ec + STEP)) → $((Ec + 2 * STEP)) at lr $LR2${enc:+ (+ corpus encode)}"
    fit1 "$st" "$s" "$((Ec + 2 * STEP))" "$LR2" $enc || { say "ABORT: seed $s cooldown 2"; exit 5; }
    cp "${st}_summary.json" "${st}_summary_e$((Ec + 2 * STEP))_cool2.json"; echo "$((Ec + 2 * STEP))" > "${st}_COOLED"
    say "seed $s: COOLED at epoch $((Ec + 2 * STEP)) — final FVU $(fvu "${st}_summary.json")${enc:+; codes written: ${dst}_codes.npz}"
  fi
done
say "=== DONE seeds [$SEEDS] ($VARIANT): $(for s in $SEEDS; do sfx=""; [ $s -ne 0 ] && sfx="_seed$s"; echo -n "s$s@e$(cat "${dst}${sfx}_COOLED") "; done)==="
