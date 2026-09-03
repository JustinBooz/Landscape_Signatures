#!/usr/bin/bash
# _run_v2_confirm.sh — v2 CLUSTERING CONFIRMATION phase (post-Leiden), all three
# backbones, adapted from scripts/one_off/finish_pipeline.sh (the v1 canonical
# finish). GATED: waits until the axis-derive CPU lane exits AND >=60G RAM is
# available (serial heavy-lane rule). Overnight-resilient: a step failure is
# logged and the chain CONTINUES (every step self-skips on re-run). s10 viz
# skipped (v1 convention). GPU steps (s09c/s07h) -> GPU 0.
set -u
R=/home/jubooz/landscape_signatures
GP=$R/graph_pipeline
CONDA=/home/jubooz/anaconda3/bin/conda
LOG=$R/v2_data/logs/v2_confirm.log
say() { echo "[v2-confirm $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
FAILED=""

say "=== armed: waiting for s32-axis-derive to exit + RAM gate ==="
while systemctl --user is-active --quiet s32-axis-derive.service; do sleep 600; done
while :; do a=$(free -g | awk '/^Mem:/{print $7}'); [ "$a" -ge 60 ] && break
  say "waiting: RAM avail=${a}G (need 60G)"; sleep 300; done

step() {  # <variant> <tag> <desc> <command...>
  local var=$1 tag=$2 desc=$3; shift 3
  say "[$var/$tag] START $desc"
  if ( cd "$GP" && env LANDSCAPE_VARIANT=$var REDUCTION_TAG=$tag \
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
        PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
        SOFTMIX_KREF_FLOOR=100 MEDOID_MIN_SIZE=100 HDBSCAN_KNN_K=50 \
        CLUSTER_MIN_SIZE=100 \
        CROSS_VARIANT_ALIGNMENT="$GP/outputs_v2_7b/cross_variant_alignment.parquet" \
        "$CONDA" run --no-capture-output -n baukultur_vpr "$@" >> "$LOG" 2>&1 ); then
    say "[$var/$tag] OK    $desc"
  else
    say "[$var/$tag] FAILED $desc (continuing; steps self-skip on re-run)"
    FAILED="$FAILED | $var:$desc"
  fi
}

confirm_variant() {  # <variant> <tag> <dir>
  local var=$1 tag=$2 dir=$3
  [ -f "$dir/leiden_${tag}_k100_snn_jaccard_res100_seed0.npy" ] \
    || { say "$var: reference Leiden missing — SKIP"; return 1; }
  say "=========== CONFIRM $var ($tag) ==========="
  step "$var" "$tag" "main 7-9.9 (stability/confidence/medoids/hdbscan/comparators)" \
       python run_pipeline.py --start 7 --end 9.9
  step "$var" "$tag" "main 11-13 (spatial/external/neg-controls; s10 viz skipped)" \
       python run_pipeline.py --start 11 --end 13
  step "$var" "$tag" "s09c soft-mixture paradigm" python -m s09c_soft_mixture
  step "$var" "$tag" "s11b nuisance control"      python -m s11b_nuisance_control
  step "$var" "$tag" "s12b STL enrichment"        python -m s12b_stl_enrichment
  step "$var" "$tag" "s07i persistent homology (k=50)" python -m s07i_persistent_homology --k 50
  step "$var" "$tag" "s07g clusterability"        python -m s07g_clusterability
  step "$var" "$tag" "s07h cross-paradigm gate"   python -m s07h_cross_paradigm
  step "$var" "$tag" "s11c location-weighted"     python -m s11c_location_weighted
  step "$var" "$tag" "s07e consensus"             python -m s07e_cross_method_consensus
  step "$var" "$tag" "s07f config benchmark"      python -m s07f_config_benchmark
  step "$var" "$tag" "s14 final assembly"         python run_pipeline.py --only 14
  say "=========== $var DONE ==========="
}

say "=== v2 confirmation chain start ==="
confirm_variant 7b_v2     native4096 "$GP/outputs_v2_7b"
confirm_variant aim_v2    native4096 "$GP/outputs_v2_aim"
confirm_variant vjepa2_v2 native1664 "$GP/outputs_v2_vjepa2"
if [ -n "$FAILED" ]; then say "COMPLETE WITH FAILURES:$FAILED"; else say "ALL DONE clean"; fi
