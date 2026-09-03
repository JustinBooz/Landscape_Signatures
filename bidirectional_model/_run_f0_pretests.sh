#!/usr/bin/env bash
# F-0 pre-tests (ARCH_TEXTURE_FUSION_PLAN.md Stage F-0). CPU-ONLY, niced —
# safe alongside GPU/webapp work. Three decisive tests, then STOP:
#   F-0.1  texture teacher projection + within-band retest (texture's last stand)
#   F-0.2  [z_img (+) v_arch] vs z_img marginal-information probe
#   F-0.3  z_img -> v_arch distillation fidelity (coverage-path decision)
# Writes F0_PRETESTS_DONE.marker + a Slack summary; applies NO decision rules
# itself (the agent applies them after and decides F-1/F-2).
set -u

REPO=/home/jubooz/landscape_signatures
GP=$REPO/graph_pipeline
LOG=$GP/outputs/arch_varch/f0_pretests.log
PY="/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python"
CONDA="/home/jubooz/anaconda3/condabin/conda run --no-capture-output -n baukultur_vpr"

mkdir -p "$GP/outputs/arch_varch"
exec >>"$LOG" 2>&1

export LANDSCAPE_VARIANT=7b
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

WEBHOOK_URL=$(grep -E '^WEBHOOK_URL=' "$REPO/.env" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
notify() {
    echo "[$(date '+%F %T')] $1"
    if [ -n "${WEBHOOK_URL:-}" ]; then
        curl -s -X POST -H 'Content-type: application/json' \
            --data "{\"text\": \"[f0-pretests] $1\"}" "$WEBHOOK_URL" >/dev/null || true
    fi
}

cd "$REPO"
notify "starting F-0 fusion pre-tests (CPU-only, nice 10)"

# ---------------------------------------------------------------------------
# F-0.1  texture teacher projection + within-band retest
# ---------------------------------------------------------------------------
nice -n 10 $CONDA python -m bidirectional_model.build_vtexture_proto
rc=$?; [ $rc -ne 0 ] && { notify "FAILED F-0.1 build_vtexture_proto (rc=$rc)"; exit 1; }
for tag_desc in "vproto:v_flora_proto.npy" "vproto_genus:v_flora_proto_genus.npy"; do
    tag=${tag_desc%%:*}; desc=${tag_desc##*:}
    nice -n 10 $CONDA python -m bidirectional_model.eval_texture_within_band \
        --descriptor "graph_pipeline/outputs/flora_vflora/$desc" \
        --descriptor-gi graph_pipeline/outputs/flora_vflora/v_flora_gi.npy \
        --tag "$tag"
    rc=$?; [ $rc -ne 0 ] && { notify "FAILED F-0.1 probe $tag (rc=$rc)"; exit 1; }
done
notify "F-0.1 done -> within_band_report_{vproto,vproto_genus}.md"

# ---------------------------------------------------------------------------
# F-0.2  v_arch marginal-information probe
# ---------------------------------------------------------------------------
nice -n 10 $CONDA python -m bidirectional_model.build_varch_concat
rc=$?; [ $rc -ne 0 ] && { notify "FAILED F-0.2 build_varch_concat (rc=$rc)"; exit 1; }
for tag_desc in "zonly:desc_zonly.npy" "zconcat:desc_concat.npy"; do
    tag=${tag_desc%%:*}; desc=${tag_desc##*:}
    nice -n 10 $CONDA python -m bidirectional_model.eval_arch_within_band \
        --descriptor "graph_pipeline/outputs/arch_varch/$desc" \
        --descriptor-gi graph_pipeline/outputs/arch_varch/v_arch_gi.npy \
        --tag "$tag"
    rc=$?; [ $rc -ne 0 ] && { notify "FAILED F-0.2 probe $tag (rc=$rc)"; exit 1; }
done
notify "F-0.2 done -> arch_within_band_report_{zonly,zconcat}.md"

# ---------------------------------------------------------------------------
# F-0.3  distillation fidelity
# ---------------------------------------------------------------------------
nice -n 10 $CONDA python -m bidirectional_model.eval_arch_distill_fidelity
rc=$?; [ $rc -ne 0 ] && { notify "FAILED F-0.3 distill fidelity (rc=$rc)"; exit 1; }

# ---------------------------------------------------------------------------
# Summary (conda python for numpy heredocs)
# ---------------------------------------------------------------------------
SUMMARY=$($PY - <<'EOF'
import json, os
GA = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/flora_arch_gate"
AV = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/arch_varch"
import csv
def headline_texture(tag):
    # mean within-band r2_img across axis_1..3 from the results csv
    p = f"{GA}/within_band_results_{tag}.csv"
    if not os.path.exists(p): return "n/a"
    rows = list(csv.DictReader(open(p)))
    vals = [float(r["r2_img"]) for r in rows
            if r["scope"] != "GLOBAL" and r["axis"] in ("axis_1","axis_2","axis_3")]
    import statistics as st
    return f"{st.mean(vals):+.3f}" if vals else "n/a"
def arch_r2(tag):
    p = f"{GA}/arch_within_band_results_{tag}.csv"
    if not os.path.exists(p): return {}
    rows = list(csv.DictReader(open(p)))
    return {r["scope"]: float(r["r2_img"]) for r in rows}
try:
    d = json.load(open(f"{AV}/distill_fidelity.json"))
    dist = f"ridge {d['ridge_cosine_mean']:.3f}/mlp {d['mlp_cosine_mean']:.3f} ({d['decision']})"
except Exception as e:
    dist = f"unread ({e})"
zo, zc = arch_r2("zonly"), arch_r2("zconcat")
def delta(k):
    return (f"{zc.get(k,float('nan')):.3f} vs {zo.get(k,float('nan')):.3f}"
            if k in zo and k in zc else "n/a")
print(f"TEXTURE proto within-band(ax1-3 mean): vproto {headline_texture('vproto')}, "
      f"genus {headline_texture('vproto_genus')} | "
      f"ARCH concat-vs-zonly R2: GLOBAL {delta('GLOBAL')}, dens32+ {delta('dens 32-1000')} | "
      f"DISTILL {dist}")
EOF
)
echo "$SUMMARY"
touch "$GP/F0_PRETESTS_DONE.marker"
notify "COMPLETE F-0 pre-tests. $SUMMARY. Reports in outputs/flora_arch_gate + outputs/arch_varch. Marker: F0_PRETESTS_DONE.marker"
