#!/usr/bin/env bash
# _run_vitl_geometry_battery.sh — the GEOMETRY BATTERY on the fourth backbone (vitl_v2, native1024),
# the same recipe the trio ran under _run_wsf_v2.sh phases 1–3 (user 2026-09-08 22:5x: "We need the vit-l
# geometry battery"). Strict-sequential, artifact-gated, resumable.
#
#   p0  edge-ceiling preflight (k=50)                                 CPU
#   p1  run_pipeline --start 2 --end 4  (s02 skip, s03 PCA diag, s04 sharded GPU kNN k 50/100/200)   GPU
#   p2  s07i H0 --k 50 (+ prefix profile k 5/10/25)                   GPU MST (rapids spawn)
#       s09 HDBSCAN density (HDBSCAN_KNN_K=50)                        GPU MST
#       s07j / s07m intrinsic dimension                               CPU
#       s07n geodesics all --k 50; concord 7b_v2 vs vitl_v2           CPU
#   p3  s05 graph + s06 Leiden (REFERENCE_ONLY, k100 snn_jaccard) → s07g clusterability (fragment floor 100)
#       s07l 7b_v2 ↔ vitl_v2 geometry concordance                     CPU
#   marker outputs_v2_vitl/VITL_GEOMETRY_BATTERY_DONE.marker
# GPU stages pause the screener unit (per-tar resume) and run on GPU 0; the 4090 belongs to the caption server.
# Launch: systemd-run --user --unit=vitl-geometry -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures \
#   /usr/bin/bash scripts/one_off/_gated_run.sh 60 vitl-geometry /usr/bin/bash scripts/one_off/_run_vitl_geometry_battery.sh
set -u
REPO=/home/jubooz/landscape_signatures; PIPE=$REPO/graph_pipeline; cd "$PIPE" || exit 1
V=vitl_v2; T=native1024; OUT=$PIPE/outputs_v2_vitl; O7=$PIPE/outputs_v2_7b
PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_RAPIDS=/home/jubooz/anaconda3/envs/rapids_umap/bin/python
CONDABIN=/home/jubooz/anaconda3/condabin; case ":$PATH:" in *":$CONDABIN:"*) : ;; *) export PATH="$CONDABIN:$PATH" ;; esac
export LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
NI="ionice -c2 -n6 nice -n10"
LOGDIR=$PIPE/wsf_v2_logs; mkdir -p "$LOGDIR" "$OUT/gates"
LOG=$REPO/v2_data/logs/vitl_geometry_battery.log
say(){ echo "[vitl-geom $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
WEBHOOK_URL=$(/usr/bin/grep -E '^WEBHOOK_URL=' "$REPO/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; return 0; }
SCREENER_PAUSED=0
screener_pause(){ if systemctl --user is-active --quiet exp-screen-g0; then systemctl --user stop exp-screen-g0; SCREENER_PAUSED=1; say "screener paused for a GPU stage"; sleep 15; fi; }
screener_resume(){ if [ "$SCREENER_PAUSED" = 1 ]; then systemctl --user reset-failed exp-screen-g0 2>/dev/null
  systemd-run --user --unit=exp-screen-g0 -p ManagedOOMPreference=avoid --working-directory=$REPO /usr/bin/bash scripts/one_off/_gated_run.sh 45 exp-screen-g0 /usr/bin/bash -c "env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 SCREEN_ORDER=forward $PY_BAUK $REPO/scripts/one_off/screen_expansion_corpuswide.py >> $REPO/v2_data/logs/exp_screen.log 2>&1" >/dev/null 2>&1
  SCREENER_PAUSED=0; say "screener resumed"; fi; }
die(){ say "FATAL: $1"; post ":x: vitl-geometry ABORTED: $1"; screener_resume; exit 1; }
have(){ [ -s "$1" ]; }
step(){ local name=$1 art=$2 gpu=$3; shift 3
  if have "$art"; then say "SKIP  $name — present ($art)"; return 0; fi
  [ "$gpu" = 1 ] && { screener_pause; export CUDA_VISIBLE_DEVICES=0; } || unset CUDA_VISIBLE_DEVICES
  local lf=$LOGDIR/vitl_${name//[^A-Za-z0-9._-]/_}.log; say "START $name -> $lf"
  $NI "$@" >>"$lf" 2>&1; local rc=$?
  [ $rc -ne 0 ] && die "$name failed rc=$rc — see $lf"
  have "$art" || die "$name rc=0 but artifact missing: $art"
  say "DONE  $name"; }
[ -f "$OUT/VITL_GEOMETRY_BATTERY_DONE.marker" ] && { say "already DONE"; exit 0; }
say "=== ViT-L geometry battery (PID $$) ==="
[ -f "$OUT/V2_ALIGNMENT_ATTESTED.marker" ] || die "vitl_v2 attestation missing"

# ---- p0 edge ceilings (always) ----
say "p0 edge ceilings"
$NI "$PY_BAUK" check_edge_ceilings.py --manifest "$OUT/manifest.parquet" --k 50 \
  --consumers s09_gpu_mst s07i_persistent_homology s07n_geodesics --json "$OUT/gates/edge_ceilings_$V.json" >>"$LOGDIR/vitl_p0.edge_ceilings.log" 2>&1 || die "edge-ceiling preflight FAILED"
# ---- p1 substrate: s02 (skip) -> s03 -> s04 sharded GPU kNN ----
# s02 is already materialised (build_vitl_variant.py; no .pt shards exist, so s02's pt-set fingerprint would refuse) — start at s03
step p1.s03_04 "$OUT/neighbors_k100_$T.npy" 1 env S04_MAX_SHARD_GB=14 "$PY_BAUK" run_pipeline.py --start 3 --end 4
for k in 50 200; do have "$OUT/neighbors_k${k}_$T.npy" || die "s04 k=$k arrays missing"; done
# prefix slices k 5/10/25 for the H0 k-profile (the trio's persistent_homology_*_k{5,10,25} inputs)
for k in 5 10 25; do
  if ! have "$OUT/neighbors_k${k}_$T.npy"; then
    say "prefix slice k=$k"
    "$PY_BAUK" - "$OUT" "$T" "$k" <<'EOF' >>"$LOGDIR/vitl_prefix.log" 2>&1 || die "prefix slice k=$k"
import sys, numpy as np, os
out, tag, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
N = np.load(f"{out}/neighbors_k50_{tag}.npy", mmap_mode="r"); D = np.load(f"{out}/distances_k50_{tag}.npy", mmap_mode="r")
np.save(f"{out}/neighbors_k{k}_{tag}.npy", np.ascontiguousarray(N[:, :k])); np.save(f"{out}/distances_k{k}_{tag}.npy", np.ascontiguousarray(D[:, :k]))
print("prefix", k, N.shape, "->", (N.shape[0], k))
EOF
  fi
done
screener_resume
# ---- p2 geometry ----
step p2.s07i "$OUT/persistent_homology_$T.json" 1 "$PY_BAUK" s07i_persistent_homology.py --k 50
for k in 5 10 25; do step "p2.s07i_k$k" "$OUT/persistent_homology_${T}_k$k.json" 1 "$PY_BAUK" s07i_persistent_homology.py --k $k --out-suffix "_k$k"; done
step p2.s09_hdbscan "$OUT/hdbscan_pointwise_labels.parquet" 1 env HDBSCAN_KNN_K=50 "$PY_BAUK" s09_hdbscan_aux.py
screener_resume
step p2.s07j "$OUT/intrinsic_dim_crosscheck_$T.json" 0 "$PY_BAUK" s07j_id_crosscheck.py
step p2.s07m "$OUT/id_extra_$T.json" 0 "$PY_BAUK" s07m_id_extra.py
[ -f "$PIPE/GEODESIC_BATTERY_CERTIFIED.marker" ] || die "s07n certification marker missing"
step p2.s07n_all "$OUT/geodesics/$T/report.md" 0 "$PY_BAUK" s07n_geodesics.py all --k 50
# identity alignment 7b_v2 <-> vitl_v2 (rows by 7B row; attested) for the cross-backbone steps
ALIGN=$OUT/cross_variant_alignment_7b_vitl.parquet
if ! have "$ALIGN"; then
  "$PY_BAUK" - "$O7" "$ALIGN" <<'EOF' >>"$LOGDIR/vitl_alignment.log" 2>&1 || die "identity alignment"
import sys, numpy as np, pandas as pd
o7, out = sys.argv[1], sys.argv[2]
m = pd.read_parquet(f"{o7}/manifest.parquet", columns=["image_uid", "image_id", "global_index"])
n = len(m); g = np.arange(n, dtype=np.int64)
pd.DataFrame({"image_uid": m.image_uid.astype(str), "image_id_7b_v2": m.image_id, "image_id_vitl_v2": m.image_id,
              "global_index_7b_v2": g, "global_index_vitl_v2": g, "confident": np.ones(n, bool)}).to_parquet(out, index=False)
print("identity alignment", n)
EOF
fi
export CROSS_VARIANT_ALIGNMENT=$ALIGN
CJ=$O7/geodesics/native4096/concord_7b_v2-native4096_vs_vitl_v2-native1024.json
step p2.s07n_concord "$CJ" 0 env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY_BAUK" s07n_geodesics.py concord --k 50 \
  --variant-a 7b_v2 --tag-a native4096 --variant-b vitl_v2 --tag-b native1024 --alignment "$ALIGN"
# ---- p3 clusterability: reference graph + Leiden -> s07g; cross-backbone s07l ----
step p3.s05 "$OUT/graph_snn_jaccard_k100_$T.npz" 0 env REFERENCE_ONLY=1 "$PY_BAUK" s05_graph.py
step p3.s06 "$OUT/leiden_${T}_k100_snn_jaccard_res100_seed0.npy" 1 env REFERENCE_ONLY=1 LEIDEN_MAX_PARALLEL=1 "$PY_RAPIDS" s06_leiden.py
screener_resume
step p3.s07g "$OUT/clusterability_report.json" 0 env CLUSTER_MIN_SIZE=100 "$PY_BAUK" -m s07g_clusterability
GJ=$O7/geometry_concordance_7b_v2-native4096_vs_vitl_v2-native1024.json
step p3.s07l "$GJ" 0 env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 "$PY_BAUK" s07l_geometry_concordance.py \
  --variant-a 7b_v2 --tag-a native4096 --variant-b vitl_v2 --tag-b native1024 --alignment "$ALIGN"
touch "$OUT/VITL_GEOMETRY_BATTERY_DONE.marker"
screener_resume
say "DONE — ViT-L geometry battery"
post ":white_check_mark: ViT-L geometry battery DONE (H0, HDBSCAN, ID, geodesics, s07g, 7B concordance)"
