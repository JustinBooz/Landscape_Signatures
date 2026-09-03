#!/usr/bin/bash
# Cross-model SAE match, the three backbone pairs STRICTLY SEQUENTIALLY, on the
# Amendment-5 instrument (pooled-standardised permutation p primary; GPD +
# empirical reported; OT float64-stabilised; evidence npz/parquet persisted).
# Supersedes _match_sequential.sh (2026-09-02): that driver's skip-check looked
# only under outputs_v2_7b although pair 3 writes under outputs_v2_aim, and it
# accepted a summary json alone as "done" — here a pair counts as done only if
# the json AND its evidence npz exist in the ANCHOR's interrogation dir.
# Battery is re-run first; the marker sha must match the modules on disk.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$GP/outputs_v2_7b/interrogation/sae_match_seq.log
say() { echo "[match-seq2 $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "=== start (Amendment 5 instrument): re-certify then 3 pairs sequentially ==="
( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 SAE_NULL_JOBS=4 \
    "$PY" -m interrogation.sae battery --device cpu >> "$L" 2>&1 )
[ $? -ne 0 ] && { say "battery FAILED"; exit 1; }
say "battery PASS"
anchor_dir() { case "$1" in 7b_v2) echo outputs_v2_7b;; aim_v2) echo outputs_v2_aim;; vjepa2_v2) echo outputs_v2_vjepa2;; esac; }
for pair in "7b_v2,aim_v2" "7b_v2,vjepa2_v2" "aim_v2,vjepa2_v2"; do
  anchor=${pair%%,*}
  tag=$(echo "$pair" | tr ',' '_')
  out="$GP/$(anchor_dir "$anchor")/interrogation/sae_crossmodel_match_${tag}.json"
  if [ -f "$out" ] && [ -f "${out%.json}_evidence.npz" ]; then say "$pair already done (json+evidence) — skip"; continue; fi
  ok=0
  while [ $ok -lt 2 ]; do
    a=$(free -g | awk '/^Mem:/{print $7}')
    if [ "$a" -ge 45 ]; then ok=$((ok+1)); else ok=0; fi
    sleep 60
  done
  say "START $pair"
  ( cd "$GP" && env SAE_NULL_JOBS=2 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
      "$PY" -m interrogation.sae match --variants "$pair" \
      --dict-size 32768 --k 64 --n-perm 500 >> "$L" 2>&1 )
  rc=$?; say "END $pair rc=$rc"
done
say "=== ALL PAIRS DONE ==="
