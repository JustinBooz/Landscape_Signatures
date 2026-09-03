#!/usr/bin/bash
# v2 CLUSTERING phase — step 6 (GPU cuGraph Leiden) per backbone, strictly
# sequential (F9 lesson: ONE GPU job at a time). Invocation matches the
# registered WSF driver _run_wsf_v2.sh §3.2 exactly: rapids_umap env
# (baukultur has NO RAPIDS -> silent CPU fallback), LEIDEN_MAX_PARALLEL=1
# (VRAM-bound), per-variant env routing unchanged.
# Artifact-gated: a variant whose ref seed0 label file already exists is
# skipped. Fail-loud: a non-zero rc stops the chain.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
PY_RAPIDS=/home/jubooz/anaconda3/envs/rapids_umap/bin/python
LOG=$R/v2_data/logs/v2_leiden.log
say() { echo "[v2-leiden $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }

run_variant() {
  local v=$1 out=$2 tag=$3
  local ref="$out/leiden_${tag}_k100_snn_jaccard_res100_seed0.npy"
  if [ -f "$ref" ]; then say "$v: ref Leiden already present — skip"; return 0; fi
  say "$v: starting step 6 (tag $tag)"
  ( cd "$GP" && env LANDSCAPE_VARIANT=$v REDUCTION_TAG=$tag \
      LEIDEN_MAX_PARALLEL=1 "$PY_RAPIDS" run_pipeline.py --only 6 \
      >> "$LOG" 2>&1 )
  local rc=$?
  say "$v: step 6 rc=$rc"
  [ $rc -ne 0 ] && { say "ABORT: $v failed"; return $rc; }
  [ -f "$ref" ] || { say "ABORT: $v rc=0 but ref artifact missing: $ref"; return 9; }
  say "$v: ref artifact verified"
  return 0
}

say "=== v2 Leiden chain start ==="
run_variant 7b_v2     "$GP/outputs_v2_7b"     native4096 || exit 1
run_variant aim_v2    "$GP/outputs_v2_aim"    native4096 || exit 1
run_variant vjepa2_v2 "$GP/outputs_v2_vjepa2" native1664 || exit 1
say "=== v2 Leiden chain COMPLETE (all three backbones) ==="
