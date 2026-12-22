#!/usr/bin/env bash
# _run_isolated_geometry_20260924.sh <arm: iso|rec|lo> <mode: full|reduced> <gpu: 0|1>
# The ViT-L geometry-battery recipe (_run_vitl_geometry_battery.sh) on an isolated-signal arm
# (v2/isolated_signal_recomputation_prereg.md; user 2026-09-24 03:50). Strict-sequential, artifact-gated, resumable.
#   full    : p0 edge ceilings · p1 s03 + sharded GPU kNN k 50/100/200 (+ prefixes 5/10/25) · p2 H0 k50/5/10/25, HDBSCAN, ID (s07j/s07m),
#             geodesics + geodesic concordance vs the native ViT-L CLS · p3 REFERENCE_ONLY k100 graph + Leiden → s07g, s07l concordance
#   reduced : p0 · p1 kNN k100 only (REFERENCE_ONLY; k50 and 5/10/25 as prefixes) · p2 H0, ID · p3 graph + Leiden → s07g, s07l
# Launch: systemd-run --user --unit=iso-geom-<arm> -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures \
#   /usr/bin/bash scripts/one_off/_gated_run.sh 50 iso-geom-<arm> /usr/bin/bash scripts/one_off/_run_isolated_geometry_20260924.sh <arm> <mode> <gpu>
set -u
ARM=${1:?arm}; MODE=${2:?mode}; GPU=${3:?gpu}
REPO=/home/jubooz/landscape_signatures; PIPE=$REPO/graph_pipeline; cd "$PIPE" || exit 1
case $ARM in iso) V=vitl_iso_v2;; rec) V=vitl_rec_v2;; lo) V=vitl_lo_v2;; tunnel) V=vitl_tunnel_v2;; content) V=vitl_content_v2;; regionfirst) V=vitl_regionfirst_v2;; *) echo "bad arm $ARM"; exit 1;; esac
T=native1024; OUT=$PIPE/outputs_v2_vitl_$ARM; OV=$PIPE/outputs_v2_vitl
[ "$ARM" = content ] && OUT=$PIPE/outputs_v2_vitl_content_geometry
[ "$ARM" = regionfirst ] && OUT=$PIPE/outputs_v2_vitl_regionfirst_geometry
PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_RAPIDS=/home/jubooz/anaconda3/envs/rapids_umap/bin/python
CONDABIN=/home/jubooz/anaconda3/condabin; case ":$PATH:" in *":$CONDABIN:"*) : ;; *) export PATH="$CONDABIN:$PATH" ;; esac
export LANDSCAPE_VARIANT=$V REDUCTION_TAG=$T PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
if [ "$GPU" = 1 ]; then SHARD=10; VRAM=16; else SHARD=14; VRAM=20; fi
NI="ionice -c2 -n6 nice -n10"
LOGDIR=$PIPE/wsf_v2_logs; mkdir -p "$LOGDIR" "$OUT/gates"
LOG=$REPO/v2_data/logs/isolated_geometry_${ARM}.log
say(){ echo "[iso-geom-$ARM $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ say "FATAL: $1"; exit 1; }
have(){ [ -s "$1" ]; }
step(){ local name=$1 art=$2 gpu=$3; shift 3
  if have "$art"; then say "SKIP  $name — present"; return 0; fi
  [ "$gpu" = 1 ] && export CUDA_VISIBLE_DEVICES=$GPU || unset CUDA_VISIBLE_DEVICES
  local lf=$LOGDIR/iso_${ARM}_${name//[^A-Za-z0-9._-]/_}.log; say "START $name -> $lf"
  $NI "$@" >>"$lf" 2>&1; local rc=$?
  [ $rc -ne 0 ] && die "$name failed rc=$rc — see $lf"
  have "$art" || die "$name rc=0 but artifact missing: $art"
  say "DONE  $name"; }
step_retry(){ local tries=3 i; for i in $(seq 1 $tries); do  # s04 resumes per shard; the display card's watchdog can kill a long kernel
  local name=$1 art=$2 gpu=$3; if have "$art"; then say "SKIP  $name — present"; return 0; fi
  [ "$gpu" = 1 ] && export CUDA_VISIBLE_DEVICES=$GPU || unset CUDA_VISIBLE_DEVICES
  local lf=$LOGDIR/iso_${ARM}_${name//[^A-Za-z0-9._-]/_}.log; say "START $name (try $i) -> $lf"
  $NI "${@:4}" >>"$lf" 2>&1; local rc=$?
  if [ $rc -eq 0 ] && have "$art"; then say "DONE  $name"; return 0; fi
  say "retry: $name rc=$rc"; sleep 60; done; die "$1 failed after $tries tries"; }
prefix(){ local src=$1 k=$2; have "$OUT/neighbors_k${k}_$T.npy" && return 0; say "prefix slice k=$k from k=$src"
  "$PY_BAUK" - "$OUT" "$T" "$src" "$k" <<'PYEOF' >>"$LOGDIR/iso_${ARM}_prefix.log" 2>&1 || die "prefix slice k=$k"
import sys, numpy as np
out, tag, src, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
N = np.load(f"{out}/neighbors_k{src}_{tag}.npy", mmap_mode="r"); D = np.load(f"{out}/distances_k{src}_{tag}.npy", mmap_mode="r")
np.save(f"{out}/neighbors_k{k}_{tag}.npy", np.ascontiguousarray(N[:, :k])); np.save(f"{out}/distances_k{k}_{tag}.npy", np.ascontiguousarray(D[:, :k]))
print("prefix", src, "->", k, N.shape[0])
PYEOF
}
[ -f "$OUT/ISOLATED_GEOMETRY_DONE.marker" ] && { say "already DONE"; exit 0; }
[ -f "$OUT/V2_ALIGNMENT_ATTESTED.marker" ] || die "$V attestation missing"
say "=== isolated-signal geometry: arm $ARM ($V), mode $MODE, GPU $GPU (PID $$) ==="
# ---- p0 edge ceilings ----
have "$OUT/gates/edge_ceilings_$V.json" || { say "p0 edge ceilings"
  $NI "$PY_BAUK" check_edge_ceilings.py --manifest "$OUT/manifest.parquet" --k 50 --consumers s09_gpu_mst s07i_persistent_homology s07n_geodesics \
    --json "$OUT/gates/edge_ceilings_$V.json" >>"$LOGDIR/iso_${ARM}_p0.edge_ceilings.log" 2>&1 || die "edge-ceiling preflight FAILED"; }
# ---- p1 substrate ----
if [ "$MODE" = full ]; then
  step_retry p1.s03_04 "$OUT/neighbors_k200_$T.npy" 1 env S04_MAX_SHARD_GB=$SHARD S04_VRAM_BUDGET_GB=$VRAM "$PY_BAUK" run_pipeline.py --start 3 --end 4
  for k in 50 100 200; do have "$OUT/neighbors_k${k}_$T.npy" || die "s04 k=$k arrays missing"; done
else
  step_retry p1.s03_04 "$OUT/neighbors_k100_$T.npy" 1 env REFERENCE_ONLY=1 S04_MAX_SHARD_GB=$SHARD S04_VRAM_BUDGET_GB=$VRAM "$PY_BAUK" run_pipeline.py --start 3 --end 4
  prefix 100 50
fi
for k in 5 10 25; do prefix 50 $k; done
# ---- p2 geometry ----
step p2.s07i "$OUT/persistent_homology_$T.json" 1 "$PY_BAUK" s07i_persistent_homology.py --k 50
for k in 5 10 25; do step "p2.s07i_k$k" "$OUT/persistent_homology_${T}_k$k.json" 1 "$PY_BAUK" s07i_persistent_homology.py --k $k --out-suffix "_k$k"; done
[ "$MODE" = full ] && step p2.s09_hdbscan "$OUT/hdbscan_pointwise_labels.parquet" 1 env HDBSCAN_KNN_K=50 "$PY_BAUK" s09_hdbscan_aux.py
step p2.s07j "$OUT/intrinsic_dim_crosscheck_$T.json" 0 "$PY_BAUK" s07j_id_crosscheck.py
step p2.s07m "$OUT/id_extra_$T.json" 0 "$PY_BAUK" s07m_id_extra.py
ALIGN=$OUT/cross_variant_alignment_vitl_${ARM}.parquet
if [ "$ARM" = regionfirst ]; then
  # This variant compacts eligible original rows. An identity map would
  # silently compare different photographs after the first omitted row.
  have "$ALIGN" || die "region-first rowmap missing; rerun prepare_region_first_geometry_variant.py"
  "$PY_BAUK" - "$OUT" "$ALIGN" <<'PYEOF' >>"$LOGDIR/iso_${ARM}_alignment.log" 2>&1 || die "region-first identity alignment"
import sys, numpy as np, pandas as pd
from pathlib import Path
out, path = Path(sys.argv[1]), Path(sys.argv[2])
rows = np.load(out / 'original_row.npy', mmap_mode='r')
m = pd.read_parquet(out / 'manifest.parquet', columns=['global_index', 'original_global_index', 'image_uid', 'image_id'])
a = pd.read_parquet(path, columns=['image_uid', 'image_id_vitl_v2',
    'image_id_vitl_regionfirst_v2', 'global_index_vitl_v2',
    'global_index_vitl_regionfirst_v2', 'confident'])
n = len(rows)
assert len(m) == len(a) == n
assert np.array_equal(m.global_index.to_numpy(), np.arange(n))
assert np.array_equal(m.original_global_index.to_numpy(), rows)
assert np.array_equal(a.global_index_vitl_v2.to_numpy(), rows)
assert np.array_equal(a.global_index_vitl_regionfirst_v2.to_numpy(), np.arange(n))
assert a.confident.to_numpy().all()
assert np.array_equal(m.image_uid.to_numpy(), a.image_uid.to_numpy())
assert np.array_equal(m.image_id.to_numpy(), a.image_id_vitl_v2.to_numpy())
assert np.array_equal(m.image_id.to_numpy(), a.image_id_vitl_regionfirst_v2.to_numpy())
print('region-first alignment VERIFIED', n, 'dense rows against original rows and UIDs', flush=True)
PYEOF
elif ! have "$ALIGN"; then
  "$PY_BAUK" - "$OV" "$ALIGN" "$V" <<'PYEOF' >>"$LOGDIR/iso_${ARM}_alignment.log" 2>&1 || die "identity alignment"
import sys, numpy as np, pandas as pd
ov, out, v = sys.argv[1], sys.argv[2], sys.argv[3]
m = pd.read_parquet(f"{ov}/manifest.parquet", columns=["image_uid", "image_id", "global_index"]); n = len(m); g = np.arange(n, dtype=np.int64)
pd.DataFrame({"image_uid": m.image_uid.astype(str), "image_id_vitl_v2": m.image_id, f"image_id_{v}": m.image_id,
              "global_index_vitl_v2": g, f"global_index_{v}": g, "confident": np.ones(n, bool)}).to_parquet(out, index=False)
print("identity alignment", n)
PYEOF
fi
export CROSS_VARIANT_ALIGNMENT=$ALIGN
if [ "$MODE" = full ]; then
  [ -f "$PIPE/GEODESIC_BATTERY_CERTIFIED.marker" ] || die "s07n certification marker missing"
  step p2.s07n_all "$OUT/geodesics/$T/report.md" 0 "$PY_BAUK" s07n_geodesics.py all --k 50
  CJ=$OV/geodesics/$T/concord_vitl_v2-${T}_vs_${V}-${T}.json
  step p2.s07n_concord "$CJ" 0 env LANDSCAPE_VARIANT=vitl_v2 "$PY_BAUK" s07n_geodesics.py concord --k 50 \
    --variant-a vitl_v2 --tag-a $T --variant-b $V --tag-b $T --alignment "$ALIGN"
fi
# ---- p3 clusterability + concordance ----
step p3.s05 "$OUT/graph_snn_jaccard_k100_$T.npz" 0 env REFERENCE_ONLY=1 "$PY_BAUK" s05_graph.py
step p3.s06 "$OUT/leiden_${T}_k100_snn_jaccard_res100_seed0.npy" 1 env REFERENCE_ONLY=1 LEIDEN_MAX_PARALLEL=1 "$PY_RAPIDS" s06_leiden.py
step p3.s07g "$OUT/clusterability_report.json" 0 env CLUSTER_MIN_SIZE=100 "$PY_BAUK" -m s07g_clusterability
GJ=$OV/geometry_concordance_vitl_v2-${T}_vs_${V}-${T}.json
step p3.s07l "$GJ" 0 env LANDSCAPE_VARIANT=vitl_v2 "$PY_BAUK" s07l_geometry_concordance.py \
  --variant-a vitl_v2 --tag-a $T --variant-b $V --tag-b $T --alignment "$ALIGN"
touch "$OUT/ISOLATED_GEOMETRY_DONE.marker"
say "DONE — isolated-signal geometry, arm $ARM ($MODE)"
