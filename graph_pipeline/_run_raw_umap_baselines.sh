#!/bin/bash
# Raw-fed UMAP baselines (2026-06-07, user-requested; closes run-summary §7
# item 6): genuinely-raw FULL-DATA UMAP per backbone via the s04 kNN
# (`s03b --precomputed-knn --from-raw`, CPU/numba — never loads the embedding
# matrix), then the LEAN treatment (kNN@REF_K -> snn_jaccard graph -> reference
# Leiden) on the umap tag so it joins the s07e baseline axis like every other
# DR tier. DIAGNOSTIC BASELINE ONLY — no DR is ever promoted (canon: raw).
# Parked on BACKBONE_PARITY_DONE (CPU is contested until then; also keeps the
# consensus-refresh ordering clean — a later s07e rerun can pick these up).
# Marker: RAW_UMAP_BASELINES_DONE.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=raw_umap_baselines.log
NI="ionice -c2 -n7 nice -n15"
mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local nm="$1" lf="$2"; shift 2; mark "START $nm -> $lf"
  $NI "$@" >"$lf" 2>&1; local rc=$?; mark "END $nm rc=$rc"; return $rc; }

mark "=== raw-UMAP baselines lane (PID $$) — waiting on BACKBONE_PARITY_DONE ==="
w=0
until [ -f BACKBONE_PARITY_DONE.marker ]; do sleep 600; w=$((w+600))
  [ $((w%14400)) -eq 0 ] && mark "…waiting on parity (${w}s)"; done
mark "parity done — building raw UMAP per backbone (CPU, niced)"

UDIM=64
for cfg in "7b:native4096:outputs" "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VAR TAG OUT <<< "$cfg"
  export LANDSCAPE_VARIANT=$VAR
  UTAG="umap${UDIM}"
  if [ ! -f "$OUT/neighbors_k100_${TAG}.npy" ]; then
    mark "SKIP $VAR — no s04 kNN for $TAG"; continue
  fi
  # 1. full-data raw-fed UMAP from the s04 kNN (skip if the embedding exists)
  if ls "$OUT"/*${UTAG}*.mmap >/dev/null 2>&1 || [ -s "$OUT/${UTAG}.mmap" ]; then
    mark "$VAR: $UTAG embedding exists — skip s03b"
  else
    REDUCTION_TAG=$TAG run "s03b_rawumap_$VAR" "rawumap_s03b_$VAR.log" \
      $CONDA run --no-capture-output -n baukultur_vpr python s03b_nonlinear_dr.py \
      --methods umap --dims $UDIM --from-raw --precomputed-knn --umap-parallel \
      || { post ":warning: raw-UMAP s03b FAILED for $VAR (rawumap_s03b_$VAR.log) — continuing with others"; continue; }
  fi
  # 2. LEAN treatment on the umap tag: kNN@REF_K -> snn graph -> reference Leiden
  LEAN_COMPARISON=1 REDUCTION_TAG=$UTAG run "s04_${UTAG}_$VAR" "rawumap_s04_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 4 \
    || { post ":warning: raw-UMAP s04 FAILED for $VAR"; continue; }
  LEAN_COMPARISON=1 REDUCTION_TAG=$UTAG run "s05_${UTAG}_$VAR" "rawumap_s05_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python run_pipeline.py --only 5 \
    || { post ":warning: raw-UMAP s05 FAILED for $VAR"; continue; }
  # s06 Leiden MUST run in rapids_umap (cugraph) or it silently falls to slow
  # CPU igraph (GPU-routing rule). s04 (faiss-gpu) + s05 (numba) stay in
  # baukultur_vpr above — only Leiden needs the RAPIDS env.
  LEAN_COMPARISON=1 REDUCTION_TAG=$UTAG run "s06_${UTAG}_$VAR" "rawumap_s06_$VAR.log" \
    $CONDA run --no-capture-output -n rapids_umap python run_pipeline.py --only 6 \
    || { post ":warning: raw-UMAP s06 FAILED for $VAR"; continue; }
  post ":sparkles: raw-fed UMAP baseline complete for $VAR ($UTAG: embedding + LEAN kNN/graph/Leiden)."
done
touch RAW_UMAP_BASELINES_DONE.marker
post ":white_check_mark: Raw-fed UMAP baselines DONE for all available backbones — umap${UDIM} now a first-class diagnostic tier (re-run s07e to fold it into the consensus axis when desired)."
mark "=== raw-UMAP lane complete ==="
