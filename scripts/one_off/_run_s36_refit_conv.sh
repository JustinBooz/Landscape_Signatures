#!/usr/bin/env bash
# Region SAE Amendment 5 (user 2026-09-15 15:13 / 15:35 / 16:20 "fix the sequencing now"): fit the primary 8x8 config TO
# CONVERGENCE by RESUMING the three 40-epoch seeds (tag `conv`) in 10-epoch increments; a seed stops when its held-out FVU
# improved by < 0.0005 over the last 10 epochs (or at 200 epochs). Then the e40 chain tail on the converged seed 0:
# seed-cos diag -> corpus re-score (EXTERNAL_3) -> panel -> link -> consensus -> s37 reg. 3. Never edit while running.
set -u
cd /home/jubooz/landscape_signatures/graph_pipeline
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python; LOG=../v2_data/logs/s36_region_sae_conv.log
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True S36_TAG=conv
export SAE_NULL_JOBS=${SAE_NULL_JOBS:-3}
GPU=${FIT_GPU:-1}; STOP_DELTA=0.0005; STEP=10; CAP=${CAP:-1000}
say(){ echo "[s36-conv $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
base=outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64
fvu(){ python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["eval_fvu_spatial_holdout"])' "$1"; }
# --- prepare the conv config dirs from the e40 checkpoints (once)
for s in 0 1 2; do
  od=${base}_s${s}_conv; src=${base}_s${s}_e40
  if [ ! -f "$od/ckpt.pt" ]; then
    mkdir -p "$od"; cp "$src/ckpt.pt" "$src/params.pt" "$src/block_ids.npy" "$od/"; cp "$src/summary.json" "$od/summary_e40.json"
    say "seed $s: conv dir prepared from e40 (ckpt step $(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["steps"])' "$src/summary.json"))"
  fi
done
say "=== battery ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py battery >>"$LOG" 2>&1 || { say "ABORT: battery FAIL"; exit 2; }
# --- increments: a seed whose summary.json is PRESENT is skipped by s36 fit (= converged); a seed to continue has it removed
# start from the last recorded curve point (restart-safe: a seed mid-increment resumes its checkpoint and trains to E)
E0=40; for s in 0 1 2; do od=${base}_s${s}_conv; last=$(ls "$od"/summary_e*.json 2>/dev/null | sed -E 's/.*_e([0-9]+)\.json/\1/' | sort -n | tail -1); [ -n "$last" ] && [ "$last" -gt "$E0" ] && E0=$last; done
E=$((E0 + STEP)); say "resuming the curve at epoch $E (last recorded point $E0)"
while [ $E -le $CAP ]; do
  todo=0
  for s in 0 1 2; do
    od=${base}_s${s}_conv
    [ -f "$od/CONVERGED" ] && continue
    rm -f "$od/summary.json"; todo=1
  done
  [ $todo -eq 0 ] && break
  say "=== fit to epoch $E (seeds not yet converged) on GPU $GPU ==="
  ok=0; for attempt in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$GPU $PY s36_region_sae.py fit --primary-only --epochs $E >>"$LOG" 2>&1 && { ok=1; break; }
    say "fit rc!=0 (attempt $attempt) — retry in 120 s"; sleep 120
  done
  [ $ok -eq 1 ] || { say "ABORT: fit to epoch $E never completed"; exit 4; }
  for s in 0 1 2; do
    od=${base}_s${s}_conv
    [ -f "$od/CONVERGED" ] && continue
    [ -f "$od/summary.json" ] || { say "ABORT: seed $s has no summary after the fit"; exit 5; }
    cp "$od/summary.json" "$od/summary_e${E}.json"
    prev=$((E - STEP)); cur=$(fvu "$od/summary_e${E}.json"); pv=$(fvu "$od/summary_e${prev}.json")
    d=$(python3 -c "print(f'{float(sys.argv[1]) - float(sys.argv[2]):.5f}')" "$pv" "$cur" 2>/dev/null || python3 -c "import sys;print(f'{float(sys.argv[1]) - float(sys.argv[2]):.5f}')" "$pv" "$cur")
    say "seed $s: epoch $E FVU $cur (prev $pv, gain $d)"
    if python3 -c "import sys;sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$d" "$STOP_DELTA"; then
      echo "$E" > "$od/CONVERGED"; say "seed $s: CONVERGED at epoch $E (gain $d < $STOP_DELTA); summary.json kept as final"
    fi
  done
  E=$((E + STEP))
done
for s in 0 1 2; do od=${base}_s${s}_conv; [ -f "$od/CONVERGED" ] || { echo "$((E - STEP))" > "$od/CONVERGED"; say "seed $s: cap reached at epoch $((E - STEP)) — treated as converged"; }; [ -f "$od/summary.json" ] || cp "$od/summary_e$(cat "$od/CONVERGED").json" "$od/summary.json"; done
say "=== all seeds converged: $(for s in 0 1 2; do echo -n "s$s@e$(cat ${base}_s${s}_conv/CONVERGED) "; done)==="
say "=== seed-cos diag (conv) ==="; (cd .. && S36_TAG=conv $PY scripts/one_off/_s36_seed_cos_diag.py >>"$LOG" 2>&1) || say "seed-cos diag failed (non-fatal)"
stage(){ local name=$1; shift; for attempt in 1 2 3 4 5 6; do say "=== $name on GPU $GPU (attempt $attempt) ==="; CUDA_VISIBLE_DEVICES=$GPU $PY s36_region_sae.py "$@" >>"$LOG" 2>&1 && return 0; sleep 120; done; say "ABORT: $name"; exit 6; }
if python3 -c "import json,sys; sys.exit(0 if json.load(open('${base}_s0_conv/score_meta.json')).get('complete') else 1)" 2>/dev/null; then say "corpus codes complete — skip"; else stage score score --root /media/jubooz/EXTERNAL_3/v2_patch_vitl; fi
say "=== panel ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py panel >>"$LOG" 2>&1 || { say "ABORT: panel"; exit 7; }
say "=== link ==="; CUDA_VISIBLE_DEVICES= $PY s36_region_sae.py link >>"$LOG" 2>&1 || { say "ABORT: link"; exit 8; }
cd /home/jubooz/landscape_signatures
say "=== consensus atoms (conv) ==="; S36_TAG=conv /usr/bin/bash scripts/one_off/_run_s36_consensus.sh || say "consensus failed (non-fatal, rerunnable)"
systemctl --user reset-failed s37-region-terms 2>/dev/null
systemd-run --user -p ManagedOOMPreference=avoid --setenv=S36_TAG=conv --unit s37-region-terms --working-directory=/home/jubooz/landscape_signatures /usr/bin/bash scripts/one_off/_gated_run.sh 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh && say "launched s37-region-terms (conv, gate 40G)"
say "=== ALL DONE (conv) ==="
