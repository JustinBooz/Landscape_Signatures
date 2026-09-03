#!/bin/bash
# Backbone DR-parity lane (2026-06-07, user-mandated): ALL THREE backbones get the
# same treatment, internal metrics, and cross-backbone comparisons —
#   PCA tiers 128/256/512/1024 + reference Leiden 5-seed grid per tier,
#   within-model compression ceiling (s07l native<->pca512),
#   FAISS production-recall, then ONE consensus refresh (3-variant s07e, s07f,
#   s20 partition-sweep refresh) computed over the symmetric label set.
# Gaps closed (inventory 2026-06-07): 7b already symmetric (reference state);
#   vjepa2 = no tiers/ceiling/recall at all (chain GATE 3 is native-only);
#   vith   = tiers seed0-only, pca1024 kNN/graphs reclaimed by chain P1 (mmap
#            rebuild required), production-recall absent.
# Nonlinear DR (raw-fed UMAP) stays the separate known-gap item — equally absent
# on every backbone, so it does not break parity (run-summary §7).
# Gate: VJEPA2_CHAIN_DONE.marker. EXTRA-niced (-n15) so the concurrently-fired
# ws12 Tier-1 lane keeps precedence; phase C waits for WS12_TIER1_DONE.marker
# because it rewrites s20 outputs that ws12 produces.
# Launch (oomd-shielded — see memory: systemd-oomd kills heavy user units):
#   systemd-run --user --collect -p ManagedOOMPreference=avoid \
#     --unit=backbone-parity --working-directory=$PIPE bash _run_backbone_parity.sh
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
ALIGN="$PIPE/outputs/cross_variant_alignment.parquet"
MAIN=backbone_parity.log
NI="ionice -c2 -n7 nice -n15"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local n="$1" lf="$2"; shift 2; mark "START $n -> $lf"
  $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $n rc=$rc"
  [ $rc -ne 0 ] && echo "$n rc=$rc ($lf)" >> backbone_parity_failures.txt
  return $rc; }
df_free_gb(){ df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
guard_disk(){ local need="$1" have; have=$(df_free_gb)
  if [ "$have" -lt "$need" ]; then mark "DISK GUARD: ${have}GB < ${need}GB — $2"
    post ":x: parity lane blocked on disk (${have}GB < ${need}GB) at: $2 — free space and relaunch (everything skip-guards)."
    return 1; fi; }
gpu_busy(){ nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; }
gpu_wait(){ local w=0 max="${1:-21600}"
  while gpu_busy && [ "$w" -lt "$max" ]; do sleep 60; w=$((w+60)); done
  if gpu_busy; then mark "GPU still busy after ${max}s — proceeding (jobs may queue)"; fi; }
# seed4 label present == the 5-seed reference grid for that tier is complete
have_seed(){ [ -f "$1/leiden_$2_k100_snn_jaccard_res100_seed4.npy" ]; }

mark "================= BACKBONE DR-PARITY LANE START (PID $$) ================="
: > backbone_parity_failures.txt
w=0; until [ -f VJEPA2_CHAIN_DONE.marker ]; do sleep 300; w=$((w+300))
  [ $((w%3600)) -eq 0 ] && mark "…waiting for VJEPA2_CHAIN_DONE.marker (${w}s)"; done
mark "chain done — phase A (vjepa2 tiers + ceiling + recall)"
post ":balance_scale: DR-parity lane starting: vjepa2 PCA tiers + pca512 ceiling + recall; vith tier seed top-up + pca1024 rebuild + recall; then 3-variant consensus refresh."

# ===== Phase A: vjepa2 ========================================================
export LANDSCAPE_VARIANT=vjepa2
guard_disk 150 "phase A (vjepa2 pca mmaps ~55G + kNN ~18G + graphs ~40G)" || exit 1
if [ -f outputs_vjepa2/pca_512.mmap ]; then mark "A: s03 skip (pca_512.mmap exists)"; else
  REDUCTION_TAG=native1664 run "A_s03_vjepa2" "parity_vjepa2_s03.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 3 \
    || { post ":x: parity A: vjepa2 s03 PCA FAILED — lane halted (parity_vjepa2_s03.log)"; exit 1; }
fi
if [ -f outputs_vjepa2/pca_1024.mmap ]; then mark "A: s03c skip (pca_1024.mmap exists)"; else
  REDUCTION_TAG=native1664 run "A_s03c_vjepa2" "parity_vjepa2_s03c.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s03c_pca_extra.py --dims 1024 \
    || { post ":x: parity A: vjepa2 s03c pca1024 FAILED — lane halted"; exit 1; }
fi
for TAG in pca128 pca256 pca512 pca1024; do
  if have_seed outputs_vjepa2 "$TAG"; then mark "A: $TAG grid complete — skip"; continue; fi
  export REDUCTION_TAG=$TAG LEAN_COMPARISON=1
  gpu_wait; run "A_s04_${TAG}" "parity_vjepa2_s04_${TAG}.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 4 || continue
  run "A_s05_${TAG}" "parity_vjepa2_s05_${TAG}.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 5 || continue
  gpu_wait; run "A_s06_${TAG}" "parity_vjepa2_s06_${TAG}.log" \
    $CONDA run --no-capture-output -n rapids_umap python run_pipeline.py --only 6
done
unset LEAN_COMPARISON; export REDUCTION_TAG=native1664
if [ -s outputs_vjepa2/geometry_concordance_native1664_vs_pca512.json ]; then
  mark "A: ceiling skip (exists)"
else
  run "A_s07l_ceiling_vjepa2" "parity_vjepa2_s07l_ceiling.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s07l_geometry_concordance.py \
    --variant-a vjepa2 --tag-a native1664 --variant-b vjepa2 --tag-b pca512
  GJ=outputs_vjepa2/geometry_concordance_native1664_vs_pca512.json
  [ -s "$GJ" ] && post ":triangular_ruler: vjepa2 within-model ceiling: $(python3 -c "import json;r=json.load(open('$GJ'));p=r.get('partition',{});print(f\"CKA(deb)={r['cka_linear_debiased']:.3f} kNN-J@100={r.get('knn_jaccard_mean_twinfree',float('nan')):.3f} AMI={p.get('ami_corrected',float('nan')):.3f}\")" 2>/dev/null)"
fi
if [ -f outputs_vjepa2/faiss_production_recall.csv ]; then mark "A: recall skip"; else
  gpu_wait; run "A_recall_vjepa2" "parity_vjepa2_recall.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s04_production_recall.py
fi
post ":white_check_mark: parity phase A (vjepa2) done."

# ===== Phase B: vith top-up ===================================================
export LANDSCAPE_VARIANT=vith16plus REDUCTION_TAG=native1280
mark "phase B (vith seed top-up + pca1024 rebuild + recall)"
for TAG in pca128 pca256 pca512; do        # kNN+graphs exist; only seeds 1-4 run
  if have_seed outputs_vith16plus "$TAG"; then mark "B: $TAG grid complete — skip"; continue; fi
  export REDUCTION_TAG=$TAG LEAN_COMPARISON=1
  gpu_wait; run "B_s06_${TAG}" "parity_vith_s06_${TAG}.log" \
    $CONDA run --no-capture-output -n rapids_umap python run_pipeline.py --only 6
done
unset LEAN_COMPARISON; export REDUCTION_TAG=native1280
if have_seed outputs_vith16plus pca1024; then mark "B: pca1024 grid complete — skip"; else
  guard_disk 60 "vith pca1024 rebuild (~46G: mmap 30G + kNN + graph)" || exit 1
  if [ ! -f outputs_vith16plus/pca_1024.mmap ]; then
    run "B_s03c_vith" "parity_vith_s03c.log" \
      $CONDA run --no-capture-output -n baukultur_vpr python s03c_pca_extra.py --dims 1024 \
      || { post ":x: parity B: vith pca1024 rebuild FAILED — lane halted"; exit 1; }
  fi
  export REDUCTION_TAG=pca1024 LEAN_COMPARISON=1
  gpu_wait; run "B_s04_pca1024" "parity_vith_s04_pca1024.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 4 \
  && run "B_s05_pca1024" "parity_vith_s05_pca1024.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 5 \
  && { gpu_wait; run "B_s06_pca1024" "parity_vith_s06_pca1024.log" \
    $CONDA run --no-capture-output -n rapids_umap python run_pipeline.py --only 6; }
  unset LEAN_COMPARISON; export REDUCTION_TAG=native1280
fi
if [ -f outputs_vith16plus/faiss_production_recall.csv ]; then mark "B: recall skip"; else
  gpu_wait; run "B_recall_vith" "parity_vith_recall.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s04_production_recall.py
fi
post ":white_check_mark: parity phase B (vith) done."

# ===== Phase C: consensus refresh over the symmetric label set ===============
w=0; until [ -f WS12_TIER1_DONE.marker ]; do sleep 600; w=$((w+600))
  [ $((w%3600)) -eq 0 ] && mark "…phase C waiting on WS12_TIER1_DONE.marker (${w}s)"; done
mark "phase C — 3-variant s07e, s07f, s20 partition-sweep refresh"
for cfg in "7b:native4096" "vith16plus:native1280" "vjepa2:native1664"; do
  IFS=: read -r VA TA <<< "$cfg"
  CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA \
    run "C_s07e_${VA}" "parity_s07e_${VA}.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python -m s07e_cross_method_consensus
done
CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
  run "C_s07f" "parity_s07f.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python -m s07f_config_benchmark || true
# s20 partition sweeps gain the new tier labelings (7b gains none — skip it).
# Only the C1 artifact + report are removed; C2-C5 checkpoints stay valid.
for cfg in "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VA TA OUT <<< "$cfg"
  rm -f "$OUT/stl_partition_sweep.parquet" "$OUT/stl_concordance_report.json"
  LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA \
    run "C_s20_refresh_${VA}" "parity_s20_${VA}.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s20_stl_concordance.py
done

if [ -s backbone_parity_failures.txt ]; then
  mark "=== PARITY LANE FINISHED WITH FAILURES: $(tr '\n' '; ' < backbone_parity_failures.txt) ==="
  post ":warning: DR-parity lane finished WITH FAILURES — see backbone_parity_failures.txt + step logs."
else
  mark "================= BACKBONE DR-PARITY LANE COMPLETE ================="
  post ":tada: DR-parity COMPLETE — all three backbones now share tiers (pca128-1024 x5 seeds), within-model pca512 ceilings, production-recall, refreshed 3-variant s07e/s07f, and full s20 partition curves."
fi
touch BACKBONE_PARITY_DONE.marker
