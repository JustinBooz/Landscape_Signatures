#!/usr/bin/env bash
# F-1 architecture-fused typology (project_semantic_subspaces.md, Option 1).
# The arch subspace of z_img carries strong SPECIFICALLY-architectural regional
# signal (canton lift 3.66; 3.35 after ⊥veg,elev,density; style_geography.md).
# This amplifies it into a reduction tag and runs the reference pipeline to see
# whether arch-forward communities become more regionally coherent.
#
#   step 1 (CPU): materialize reduced_archfused4096.mmap (λ_veg=1, λ_arch=2;
#                 tag digits MUST equal the true dim — dim_from_tag concatenates
#                 all digits and downstream probes use it as real math)
#   step 2 (GPU-gated): REFERENCE_ONLY kNN(s04, baukultur_vpr) -> graph(s05)
#                       -> leiden(s06, rapids_umap env — GPU Leiden per the
#                       env-routing table; baukultur_vpr would silently fall
#                       to slow CPU) on the tag (canonical untouched)
#   step 3 (CPU): compare fused vs canonical (AMI + canton coherence)
# Canonical artifacts are NEVER touched (all outputs are tag-scoped).
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
TAG=archfused4096
LOG=$GP/outputs/subspaces/f1_archfused.log
CONDA="/home/jubooz/anaconda3/condabin/conda run --no-capture-output -n baukultur_vpr"

mkdir -p "$GP/outputs/subspaces"
exec >>"$LOG" 2>&1
export LANDSCAPE_VARIANT=7b REDUCTION_TAG=$TAG REFERENCE_ONLY=1
# glibc arena cap: the rc-134 heap aborts struck twice during the ~5.8 GB
# best_sim/best_idx merge churn (2026-07-08); capping arenas is the standard
# mitigation for threaded numpy/faiss malloc corruption on this box.
export MALLOC_ARENA_MAX=2

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[f1-archfused] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}
gpu_busy() {
    local used apps
    used=$(/usr/bin/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    apps=$(/usr/bin/nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null \
           | grep -vi gnome-remote-desktop | grep -vE '^\s*$' | wc -l)
    [ -z "${used:-}" ] && return 0
    [ "${used}" -ge 2048 ] && return 0
    [ "${apps:-0}" -gt 0 ] && return 0
    return 1
}

cd "$REPO"

# 1. materialize (CPU, ~7 min, ~59 GB) — skipped if the tag already exists
if [ -f "$GP/outputs/reduced_${TAG}.mmap" ] && [ -f "$GP/outputs/reduced_${TAG}_shape.json" ]; then
    notify "step 1/3 reduced_${TAG}.mmap already on disk — skipping materialize"
else
    notify "step 1/3 materializing reduced_${TAG}.mmap (λ_arch=2)"
    nice -n 10 $CONDA python -m bidirectional_model.materialize_subspace_tag \
        --tag "$TAG" --lambda-veg 1.0 --lambda-arch 2.0
    rc=$?; [ $rc -ne 0 ] && { notify "FAILED materialize (rc=$rc)"; exit 1; }
fi

# 1b. SANITY GATE before any GPU time (caught the .npy-header corruption once):
#     load via the EXACT pipeline loader; require finite unit rows and a gentle
#     cos(fused, canonical) in [0.85, 0.999] — a scrambled tag reads ~0.
GATE=$(/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<PYEOF
import numpy as np, sys
sys.path.insert(0, "$GP")
import config as gp
try:
    ft = gp.load_reduced("$TAG")
    canon = gp.load_memmap(gp.normed_embeddings_path(), gp.normed_embeddings_shape_path(),
                           dtype=gp.EMBEDDING_DTYPE_STORAGE)
    i = np.linspace(0, ft.shape[0]-1, 64).astype(np.int64)
    f = np.asarray(ft[i], np.float32); c = np.asarray(canon[i], np.float32)
    cos = float(np.median((f*c).sum(1)/(np.linalg.norm(f,axis=1)*np.linalg.norm(c,axis=1))))
    ok = (np.isfinite(f).all() and abs(np.linalg.norm(f,axis=1)-1).max() < 0.02
          and 0.85 <= cos <= 0.999 and gp.dim_from_tag("$TAG") == ft.shape[1])
    print(("OK" if ok else "FAIL") + f" | median cos {cos:.3f}, dim_from_tag {gp.dim_from_tag('$TAG')}")
except Exception as e:
    print(f"FAIL | {e}")
PYEOF
)
echo "$GATE"
[[ "$GATE" != OK* ]] && { notify "tag SANITY GATE FAILED ($GATE) — NOT running the pipeline"; exit 1; }
notify "tag sanity gate passed ($GATE)" 

# 2. GPU-gated reference pipeline (kNN -> graph -> leiden), tag-scoped
notify "materialized — waiting for GPU free before s04 kNN"
cc=0
while true; do
    if gpu_busy; then cc=0; else cc=$((cc+1)); fi
    [ "$cc" -ge 2 ] && break
    sleep 120
done
cd "$GP"
for step in 4 5 6; do
    if [ "$step" -eq 6 ]; then
        ENV=rapids_umap    # GPU Leiden (env-routing table); baukultur_vpr = slow CPU fallback
    else
        ENV=baukultur_vpr  # faiss kNN + numba graph
    fi
    # Watchdog per step (same class as the extractors): rc 99/134/139 =
    # CUDA/heap/segfault aborts on this box — transient; s04 is per-shard
    # checkpointed and s05/s06 are step-level resumable, so retries are cheap.
    attempt=0
    while true; do
        attempt=$((attempt+1))
        notify "step 2/3 pipeline --only $step (env=$ENV attempt $attempt REDUCTION_TAG=$TAG REFERENCE_ONLY=1)"
        nice -n 5 /home/jubooz/anaconda3/condabin/conda run --no-capture-output -n $ENV python run_pipeline.py --only $step
        rc=$?
        if { [ "$rc" -eq 99 ] || [ "$rc" -eq 134 ] || [ "$rc" -eq 139 ]; } && [ "$attempt" -lt 8 ]; then
            notify "step $step transient failure rc=$rc (attempt $attempt/8) — retrying from checkpoint in 60s"
            sleep 60
            continue
        fi
        break
    done
    [ $rc -ne 0 ] && { notify "FAILED pipeline step $step (rc=$rc after $attempt attempts)"; exit 1; }
done
cd "$REPO"

# 3. compare vs canonical (CPU)
notify "step 3/3 comparing fused vs canonical native4096"
$CONDA python -m bidirectional_model.compare_fused_typology --fused-tag "$TAG" --canonical-tag native4096
rc=$?; [ $rc -ne 0 ] && { notify "FAILED compare (rc=$rc)"; exit 1; }

SUMMARY=$(/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'EOF'
import json
r = json.load(open("/home/jubooz/landscape_signatures/graph_pipeline/outputs/subspaces/fused_typology_compare.json"))
print(f"AMI {r['ami_fused_vs_canonical']} | canton coherence {r['canton_coherence_canonical']} "
      f"-> {r['canton_coherence_fused']} (Δ{r['coherence_delta']:+.4f}) | "
      f"communities {r['n_communities_canonical']}->{r['n_communities_fused']}")
EOF
)
touch "$GP/F1_ARCHFUSED_DONE.marker"
notify "COMPLETE F-1 archfused. $SUMMARY. Reports in outputs/subspaces/. Marker: F1_ARCHFUSED_DONE.marker"
