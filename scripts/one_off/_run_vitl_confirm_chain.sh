#!/usr/bin/env bash
# _run_vitl_confirm_chain.sh — the CLUSTERING CONFIRM CHAIN on the fourth backbone (vitl_v2/native1024):
# the trio's phase-3 recipe (_run_wsf_v2.sh phase3) + the refill driver's env (fragment floor 100), user ruling
# 2026-09-11 ~09:45 ("Vit-l confirm chain and then spatial build"). Strict-sequential, artifact-gated, resumable.
#   s05 graphs (k100 snn/mutual/mutual_snn; k50 snn; k200 snn)   CPU
#   s06 full Leiden (all resolutions + seeds; rapids)             GPU 0
#   s09 HDBSCAN-vs-Leiden contingency                             CPU
#   s07 stability + s07b confidence + s08 medoids                 GPU 0
#   s11 spatial + s12 external + s13 negative controls            GPU 0
#   s09c soft-mixture · s11b nuisance · s12b STL enrichment       CPU/GPU
#   s07h cross-paradigm gate · s07e cross-method consensus (trio partners through the identity alignment) · s14 assembly
# Launch: systemd-run --user --unit=vitl-confirm -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures \
#   /usr/bin/bash scripts/one_off/_gated_run.sh 60 vitl-confirm /usr/bin/bash scripts/one_off/_run_vitl_confirm_chain.sh
set -u
REPO=/home/jubooz/landscape_signatures; PIPE=$REPO/graph_pipeline; cd "$PIPE" || exit 1
V=vitl_v2; T=native1024; OUT=$PIPE/outputs_v2_vitl; O7=$PIPE/outputs_v2_7b
PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_RAPIDS=/home/jubooz/anaconda3/envs/rapids_umap/bin/python
CONDABIN=/home/jubooz/anaconda3/condabin; case ":$PATH:" in *":$CONDABIN:"*) : ;; *) export PATH="$CONDABIN:$PATH" ;; esac
ALIGN=$OUT/cross_variant_alignment_4v.parquet
export LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 NUMEXPR_NUM_THREADS=12
export SOFTMIX_KREF_FLOOR=100 MEDOID_MIN_SIZE=100 HDBSCAN_KNN_K=50 CLUSTER_MIN_SIZE=100 CROSS_VARIANT_ALIGNMENT=$ALIGN
NI="ionice -c2 -n6 nice -n10"
LOGDIR=$PIPE/wsf_v2_logs; mkdir -p "$LOGDIR"
LOG=$REPO/v2_data/logs/vitl_confirm_chain.log
say(){ echo "[vitl-confirm $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
die(){ say "FATAL: $1"; post ":x: vitl-confirm ABORTED: $1"; exit 1; }
have(){ case "$1" in g:*) ls ${1#g:} >/dev/null 2>&1 ;; *) [ -s "$1" ] ;; esac; }
step(){ local name=$1 art=$2; shift 2
  if have "$art"; then say "SKIP  $name — present ($art)"; return 0; fi
  local lf=$LOGDIR/vitl_${name//[^A-Za-z0-9._-]/_}.log; say "START $name -> $lf"
  $NI "$@" >>"$lf" 2>&1; local rc=$?
  [ $rc -ne 0 ] && die "$name failed rc=$rc — see $lf"
  have "$art" || die "$name rc=0 but artifact missing: $art"
  say "DONE  $name"; }
[ -f "$OUT/VITL_CONFIRM_CHAIN_DONE.marker" ] && { say "already DONE"; exit 0; }
say "=== ViT-L clustering confirm chain (PID $$) ==="
[ -f "$OUT/VITL_GEOMETRY_BATTERY_DONE.marker" ] || die "geometry battery marker missing"

# ---- alignment: the trio's table + ViT-L columns (rows by 7B row, attested) ----
if ! have "$ALIGN"; then
  "$PY_BAUK" - "$O7" "$ALIGN" <<'EOF' >>"$LOGDIR/vitl_alignment4v.log" 2>&1 || die "4-variant alignment"
import sys, pandas as pd
o7, out = sys.argv[1], sys.argv[2]
a = pd.read_parquet(f"{o7}/cross_variant_alignment.parquet")
a["image_id_vitl_v2"] = a["image_id_7b_v2"]; a["global_index_vitl_v2"] = a["global_index_7b_v2"]
a.to_parquet(out, index=False); print("alignment 4v", len(a), list(a.columns))
EOF
fi
# ---- canonical config sidecar for the assembly step (single native config; nothing to select) ----
if ! have "$OUT/canonical_config.json"; then
  python3 - "$OUT" <<'EOF' || die "canonical_config"
import json, sys
out = sys.argv[1]
json.dump({"variant": "vitl_v2", "tag": "native1024", "pca_dim": None, "composite_score": None, "selection": "fourth backbone: the single native config (no DR grid; ruling 2026-09-06 ~21:30 / 2026-09-11 ~09:45)", "provisional": False, "n_eligible": 1}, open(f"{out}/canonical_config.json", "w"), indent=2)
EOF
fi
# ---- s05 graphs ----
step s05_k100 "$OUT/graph_mutual_snn_jaccard_k100_$T.npz" "$PY_BAUK" s05_graph.py --k 100 --graph-types snn_jaccard mutual mutual_snn_jaccard
step s05_k50  "$OUT/graph_snn_jaccard_k50_$T.npz"  "$PY_BAUK" s05_graph.py --k 50  --graph-types snn_jaccard
step s05_k200 "$OUT/graph_snn_jaccard_k200_$T.npz" "$PY_BAUK" s05_graph.py --k 200 --graph-types snn_jaccard
# ---- s06 full Leiden (GPU 0) ----
step s06_leiden "$OUT/leiden_${T}_k100_snn_jaccard_res100_seed1.npy" env LEIDEN_MAX_PARALLEL=1 "$PY_RAPIDS" run_pipeline.py --only 6
have "$OUT/cluster_labels_leiden.parquet" || die "leiden parquet missing"
# ---- s09 contingency, s07/s07b/s08, s11-s13 ----
step s09_contingency "$OUT/hdbscan_vs_leiden_contingency.csv" "$PY_BAUK" s09_hdbscan_aux.py
step s07_08 "g:$OUT/cluster_medoids_res*.parquet" "$PY_BAUK" run_pipeline.py --start 7 --end 8
step s11_13 "$OUT/negative_control_pvalues.parquet" "$PY_BAUK" run_pipeline.py --start 11 --end 13
have "g:$OUT/external_validation_summary_*.csv" || die "s12 external validation missing"
step s09c "$OUT/softmix_summary_$T.csv" "$PY_BAUK" s09c_soft_mixture.py
step s11b "$OUT/cluster_nuisance_control.parquet" "$PY_BAUK" s11b_nuisance_control.py
step s12b "$OUT/stl_enrichment_summary.parquet" "$PY_BAUK" s12b_stl_enrichment.py
# ---- rigor chain (fragment floor 100; the refill's steps) ----
step s07h "$OUT/cross_paradigm_support.parquet" "$PY_BAUK" -m s07h_cross_paradigm
step s07e "$OUT/cross_method_consensus.parquet" "$PY_BAUK" -m s07e_cross_method_consensus
step s14 "$OUT/cluster_signatures_summary.parquet" "$PY_BAUK" run_pipeline.py --only 14
touch "$OUT/VITL_CONFIRM_CHAIN_DONE.marker"
say "DONE — ViT-L confirm chain"
post ":white_check_mark: ViT-L clustering confirm chain DONE (s14 assembled)"
