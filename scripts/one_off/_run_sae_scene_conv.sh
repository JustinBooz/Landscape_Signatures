#!/usr/bin/env bash
# Scene (CLS) dictionary fit TO CONVERGENCE (user 2026-09-15 16:20 "fix the sequencing now"; registration
# v2/sae_fit_to_convergence_prereg.md): resume the primary 7B scene dictionary (m 32768 / k 64, matryoshka, batch 1024,
# lr 1e-3, 5-km block hold-out — the registered recipe) from its checkpoints under the tag `native4096conv`, seeds 0/1/2
# (seed 0 was at 20 epochs, seeds 1/2 at 5), in 5-epoch increments (≈ 45k steps each); a seed stops when its held-out
# FVU improved by < 0.0005 over the last increment, or at 60 epochs. Codes are NOT re-encoded per increment (--no-codes);
# the corpus encode runs once at the end. VARIANT env selects the backbone (default 7b_v2). Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO/graph_pipeline" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
VARIANT=${VARIANT:-7b_v2}; GPU=${FIT_GPU:-0}; STEP=${STEP:-5}; CAP=${CAP:-1000}; STOP_DELTA=0.0005; SEEDS=${SEEDS:-"0 1 2"}   # SEEDS: this unit's seeds (seeds split across cards, 2026-09-15 16:30)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LANDSCAPE_VARIANT=$VARIANT
case $VARIANT in 7b_v2) NT=native4096; OD=outputs_v2_7b;; aim_v2) NT=native4096; OD=outputs_v2_aim;; vjepa2_v2) NT=native1664; OD=outputs_v2_vjepa2;; vitl_v2) NT=native1024; OD=outputs_v2_vitl;; *) echo "unknown variant"; exit 1;; esac
TAG=${NT}conv; LOG=$REPO/v2_data/logs/sae_scene_conv_${VARIANT}.log
say(){ echo "[sae-conv $VARIANT $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
fvu(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["eval_fvu_spatial_holdout"])' "$1"; }
ep(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["epochs_done"])' "$1"; }
D=$OD/interrogation; src=$D/sae_${NT}_m32768_k64; dst=$D/sae_${TAG}_m32768_k64
for s in 0 1 2; do
  sfx=""; [ $s -ne 0 ] && sfx="_seed$s"
  if [ ! -f "${dst}${sfx}_ckpt.pt" ]; then
    [ -f "${src}${sfx}_ckpt.pt" ] || { say "ABORT: no checkpoint ${src}${sfx}_ckpt.pt"; exit 2; }
    cp "${src}${sfx}_ckpt.pt" "${dst}${sfx}_ckpt.pt"; e0=$(ep "${src}${sfx}_summary.json"); cp "${src}${sfx}_summary.json" "${dst}${sfx}_summary_e${e0}.json"
    say "seed $s: resumes from the registered fit at epoch $e0"
  fi
done
say "=== fit to convergence: variant $VARIANT tag $TAG seeds [$SEEDS] on GPU $GPU, step $STEP, cap $CAP, stop gain < $STOP_DELTA ==="
for s in $SEEDS; do
  sfx=""; [ $s -ne 0 ] && sfx="_seed$s"
  last=$(ls "${dst}${sfx}"_summary_e*.json | sed -E 's/.*_e([0-9]+)\.json/\1/' | sort -n | tail -1)
  [ -f "${dst}${sfx}_CONVERGED" ] && { say "seed $s already converged at epoch $(cat "${dst}${sfx}_CONVERGED")"; continue; }
  E=$((last + STEP))
  while [ $E -le $CAP ]; do
    say "seed $s: fit to epoch $E"
    ok=0; for attempt in 1 2 3 4; do
      CUDA_VISIBLE_DEVICES=$GPU $PY -m interrogation.sae fit --variant $VARIANT --tag $TAG --dict-size 32768 --k 64 --epochs $E --batch 1024 --lr 1e-3 --matryoshka --seed $s --device cuda --no-codes >>"$LOG" 2>&1 && { ok=1; break; }
      say "  rc!=0 (attempt $attempt) — retry in 120 s"; sleep 120
    done
    [ $ok -eq 1 ] || { say "ABORT: seed $s fit to epoch $E never completed"; exit 4; }
    cp "${dst}${sfx}_summary.json" "${dst}${sfx}_summary_e${E}.json"
    prev=$((E - STEP)); cur=$(fvu "${dst}${sfx}_summary_e${E}.json"); pv=$(fvu "${dst}${sfx}_summary_e${prev}.json" 2>/dev/null || echo "$cur")
    d=$(python3 -c "import sys;print(f'{float(sys.argv[1]) - float(sys.argv[2]):.5f}')" "$pv" "$cur")
    say "seed $s: epoch $E FVU $cur (prev $pv, gain $d)"
    if [ "$E" -gt "$((last + STEP))" ] || [ $s -eq 0 ]; then
      python3 -c "import sys;sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$d" "$STOP_DELTA" && { echo "$E" > "${dst}${sfx}_CONVERGED"; say "seed $s: CONVERGED at epoch $E"; break; }
    fi
    E=$((E + STEP))
  done
  [ -f "${dst}${sfx}_CONVERGED" ] || { echo "$((E - STEP))" > "${dst}${sfx}_CONVERGED"; say "seed $s: cap reached — treated as converged at epoch $((E - STEP))"; }
done
say "=== seeds [$SEEDS] converged: $(for s in $SEEDS; do sfx=""; [ $s -ne 0 ] && sfx="_seed$s"; echo -n "s$s@e$(cat "${dst}${sfx}_CONVERGED") "; done)==="
case " $SEEDS " in *" 0 "*) ;; *) say "=== DONE seeds [$SEEDS] (no encode: seed 0 belongs to another unit) ==="; exit 0;; esac
say "=== corpus encode of the converged seed 0 (codes) ==="
CUDA_VISIBLE_DEVICES=$GPU $PY -m interrogation.sae fit --variant $VARIANT --tag $TAG --dict-size 32768 --k 64 --epochs $(cat "${dst}_CONVERGED") --batch 1024 --lr 1e-3 --matryoshka --seed 0 --device cuda >>"$LOG" 2>&1 && say "codes written: ${dst}_codes.npz" || say "ABORT: corpus encode failed"
say "=== DONE ($VARIANT) — downstream (cross-model matches, zone/lineage atoms, DINO.txt atom pass, caption selections) re-run on tag $TAG as dated amendments ==="
