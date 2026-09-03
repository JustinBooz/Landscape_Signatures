#!/usr/bin/bash
# Cross-model match: the three backbone pairs STRICTLY SEQUENTIALLY.
# Measured (probe 2026-08-29): 85 s/permutation serial, ~9.8 GB working set;
# with 6 fork-workers ~35-45 s/perm. Three pairs in PARALLEL needed ~100 GB
# and were all OOM-killed, so they run one at a time — slower on paper,
# infinitely faster than three simultaneous deaths.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$GP/outputs_v2_7b/interrogation/sae_match_seq.log
say() { echo "[match-seq $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "=== start: re-certify then 3 pairs sequentially ==="
( cd "$GP" && env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 SAE_NULL_JOBS=6 \
    "$PY" -m interrogation.sae battery --device cpu >> "$L" 2>&1 )
[ $? -ne 0 ] && { say "battery FAILED"; exit 1; }
say "battery PASS"
for pair in "7b_v2,aim_v2" "7b_v2,vjepa2_v2" "aim_v2,vjepa2_v2"; do
  tag=$(echo "$pair" | tr ',' '_')
  out="$GP/outputs_v2_7b/interrogation/sae_crossmodel_match_${tag}.json"
  if [ -f "$out" ]; then say "$pair already done — skip"; continue; fi
  # wait for real headroom before each pair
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
  say "END $pair rc=$?"
done
say "=== ALL PAIRS DONE ==="
