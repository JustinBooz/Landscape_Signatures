#!/usr/bin/bash
# SAE fit grid — registered spec (design_sae_crossmodel.md §3, AMENDED
# 2026-08-15 to the interpretability-lab minimum): CLS level, dict {16384,
# 32768} x k {32,64} x seeds {0,1,2} on all three backbones, PRIMARY =
# 32768/k64, plus the 32x anchor arm (dict 131072, 7B, seed 0).
# ONE GPU job at a time (F9 lesson), 5090 (CUDA device 0), artifact-gated
# per fit (summary json exists -> skip), fail-loud.
# Driver policy (storage): full-corpus CSR codes only for seed-0 PRIMARY
# fits (3 backbones) + the anchor arm (~35 GB total); all other fits
# --no-codes (atoms + summary; stability runs on atoms, S-corpus scoring
# comes later at match time). Battery marker is enforced by `match`, not
# needed for `fit`; it exists (certified 2026-08-15).
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$R/v2_data/logs/sae_grid.log
say() { echo "[sae-grid $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

fit() {
  local v=$1 tag=$2 d=$3 k=$4 s=$5 codes=$6 epochs=${7:-5}
  local out="$GP/outputs_${v/7b_v2/v2_7b}"
  out="$GP/outputs_v2_${v%_v2}"; [ "$v" = "7b_v2" ] && out="$GP/outputs_v2_7b"
  local summary="$out/interrogation/sae_${tag}_m${d}_k${k}_summary.json"
  # seed>0 fits get a _s<seed> suffix via a separate summary name check below
  if [ "$s" -ne 0 ]; then summary="$out/interrogation/sae_${tag}_m${d}_k${k}_seed${s}_summary.json"; fi
  if [ -f "$summary" ]; then say "skip $v m$d k$k s$s (done)"; return 0; fi
  local nc="--no-codes"; [ "$codes" = "codes" ] && nc=""
  say "FIT $v dict=$d k=$k seed=$s ${codes}"
  ( cd "$GP" && env LANDSCAPE_VARIANT=$v CUDA_DEVICE_ORDER=PCI_BUS_ID \
      CUDA_VISIBLE_DEVICES=${SAE_GRID_GPU:-0} OMP_NUM_THREADS=${SAE_GRID_OMP:-8} \
      "$PY" -m interrogation.sae fit --variant $v --dict-size $d --k $k \
      --seed $s --epochs $epochs --matryoshka --device cuda --stability-seeds 1 $nc \
      >> "$LOG" 2>&1 )
  local rc=$?
  say "FIT $v m$d k$k s$s rc=$rc"
  [ $rc -ne 0 ] && { say "ABORT at $v m$d k$k s$s"; exit 1; }
}

say "=== SAE grid start ==="
for v in 7b_v2:native4096 aim_v2:native4096 vjepa2_v2:native1664; do
  V=${v%%:*}; T=${v##*:}
  # primary config first, with codes at seed 0
  fit $V $T 32768 64 0 codes 20   # primary: convergence-informed budget (2026-08-23 review)
  fit $V $T 32768 64 1 nocodes
  fit $V $T 32768 64 2 nocodes
  for d in 32768 16384; do
    for k in 32 64; do
      [ "$d" = "32768" ] && [ "$k" = "64" ] && continue
      for s in 0 1 2; do fit $V $T $d $k $s nocodes; done
    done
  done
done
# 32x anchor arm, 7B only — gated: SAE_SKIP_ANCHOR=1 when the anchor runs
# as its own dedicated unit on the 5090 (2026-08-26 resequencing)
[ "${SAE_SKIP_ANCHOR:-0}" = "1" ] || fit 7b_v2 native4096 131072 64 0 codes 20
say "=== SAE grid COMPLETE ==="
