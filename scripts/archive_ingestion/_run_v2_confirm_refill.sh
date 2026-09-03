#!/usr/bin/bash
# _run_v2_confirm_refill.sh — refill the four confirm-chain steps that failed on
# 2026-09-01 (s07h -1 bincount, s07e missing rowmap env, s14 gate inputs) plus a
# forced s07g re-run (its gap w_obs silently folded sub-floor rows into the last
# community and the JSON carried no fragment-floor provenance). Serial, one
# variant at a time, GPU steps on GPU ${CONFIRM_GPU:-1} (the 4090; the 5090 is
# carrying the corpus-wide screener). The DRIVER skips a step whose output
# exists (the rigor steps don't self-skip), so this is re-runnable.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
CONDA=/home/jubooz/anaconda3/bin/conda
LOG=$R/v2_data/logs/v2_confirm.log
GPU=${CONFIRM_GPU:-1}
say() { echo "[v2-refill $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
FAILED=""

step() {  # <variant> <tag> <desc> <output> <command...>
  # The rigor steps (s07g/s07h/s07e) have NO internal skip guard — they always
  # recompute (2026-09-02: a re-armed refill relaunched the finished 7b s07g,
  # ~3 h). The driver owns the checkpoint: an existing output skips the step.
  local var=$1 tag=$2 desc=$3 out=$4; shift 4
  if [ -n "$out" ] && [ -f "$out" ]; then
    say "[$var/$tag] SKIP  $desc (output exists: $(basename "$out"))"
    return 0
  fi
  say "[$var/$tag] START $desc"
  if ( cd "$GP" && env LANDSCAPE_VARIANT=$var REDUCTION_TAG=$tag \
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
        PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 \
        SOFTMIX_KREF_FLOOR=100 MEDOID_MIN_SIZE=100 HDBSCAN_KNN_K=50 \
        CLUSTER_MIN_SIZE=100 \
        CROSS_VARIANT_ALIGNMENT="$GP/outputs_v2_7b/cross_variant_alignment.parquet" \
        "$CONDA" run --no-capture-output -n baukultur_vpr "$@" >> "$LOG" 2>&1 ); then
    say "[$var/$tag] OK    $desc"
  else
    say "[$var/$tag] FAILED $desc (continuing)"
    FAILED="$FAILED | $var:$desc"
  fi
}

refill() {  # <variant> <tag> <dir>
  local var=$1 tag=$2 dir=$3
  say "=========== REFILL $var ($tag) on GPU $GPU ==========="
  # Void ONLY a pre-fix report (older than the fragment-floor fix landing at
  # 2026-09-01 23:50). A post-fix report is kept so re-arming this driver after
  # an OOM does not redo ~3 h of s07g (2026-09-02: the 02:43 7b report was
  # voided and s07g relaunched before this guard existed).
  if [ -f "$dir/clusterability_report.json" ] && \
     [ -z "$(find "$dir/clusterability_report.json" -newermt '2026-09-01 23:50')" ]; then
    mkdir -p "$dir/VOID_fragment_fold_2026-09-01"
    mv "$dir/clusterability_report.json" "$dir/VOID_fragment_fold_2026-09-01/" && \
      say "[$var] moved pre-fix clusterability_report.json -> VOID_fragment_fold_2026-09-01/"
  fi
  step "$var" "$tag" "s07g clusterability (forced re-run, fragment floor masked)" "$dir/clusterability_report.json" python -m s07g_clusterability
  step "$var" "$tag" "s07h cross-paradigm gate" "$dir/cross_paradigm_support.parquet"  python -m s07h_cross_paradigm
  step "$var" "$tag" "s07e consensus"           "$dir/cross_method_consensus.parquet"  python -m s07e_cross_method_consensus
  step "$var" "$tag" "s14 final assembly"       ""                                     python run_pipeline.py --only 14
  say "=========== $var REFILL DONE ==========="
}

say "=== v2 confirm REFILL start (GPU $GPU) ==="
refill 7b_v2     native4096 "$GP/outputs_v2_7b"
refill aim_v2    native4096 "$GP/outputs_v2_aim"
refill vjepa2_v2 native1664 "$GP/outputs_v2_vjepa2"
if [ -n "$FAILED" ]; then say "REFILL COMPLETE WITH FAILURES:$FAILED"; else say "REFILL ALL DONE clean"; fi
