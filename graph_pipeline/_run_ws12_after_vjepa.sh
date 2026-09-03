#!/bin/bash
# WS1 + WS2 launcher (future_work.md Tier 1) — fires once the V-JEPA chain has
# fully completed (VJEPA2_CHAIN_DONE.marker), then runs the read-only Tier-1
# probes for every backbone whose canonical artifacts exist:
#   WS2a s15 localizability   WS2b s16 gradient/edges   (cheapest first)
#   WS1  s17 units -> s18 global frame -> s19 geometry/nesting
# All CPU, niced (the box may be doing other things); per-variant logs;
# webhooks per stage; marker WS12_TIER1_DONE.marker at the end.
# Variant order matters: later variants' s15/s16 reports pick up the earlier
# variants' grids for the opportunistic cross-backbone Spearman.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
# s19 nesting/null linear algebra runs on the GPU (s19_gpu, validated faithful
# vs CPU 2026-06-08) — the CPU path was inoperably slow at the CHAINS tail. Other
# ws12 steps ignore this env. Set S19_DEVICE=cpu to force the CPU reference path.
export S19_DEVICE=cuda
source "$REPO/.env" 2>/dev/null
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=ws12_tier1.log

mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local n="$1" lf="$2"; shift 2; mark "START $n -> $lf"
  ionice -c2 -n6 nice -n10 "$@" >"$lf" 2>&1; local rc=$?; mark "END $n rc=$rc"; return $rc; }

mark "================= WS1+WS2 TIER-1 LAUNCHER (PID $$) ================="
w=0
until [ -f VJEPA2_CHAIN_DONE.marker ]; do
  sleep 300; w=$((w+300))
  [ $((w%3600)) -eq 0 ] && mark "…waiting for VJEPA2_CHAIN_DONE.marker (${w}s)"
done
mark "V-JEPA chain complete — starting Tier-1 probes"
post ":rocket: WS1+WS2 Tier-1 probes starting (localizability, gradient/edges, geometry & nesting) — all backbones, CPU, niced."

for cfg in "7b:native4096:outputs" "vith16plus:native1280:outputs_vith16plus" "vjepa2:native1664:outputs_vjepa2"; do
  IFS=: read -r VAR TAG OUT <<< "$cfg"
  export LANDSCAPE_VARIANT=$VAR REDUCTION_TAG=$TAG
  if [ ! -f "$OUT/neighbors_k100_${TAG}.npy" ]; then
    mark "SKIP $VAR — no canonical kNN ($OUT/neighbors_k100_${TAG}.npy)"; continue
  fi
  if [ ! -f "$OUT/META_ALIGNMENT_REPAIRED.marker" ]; then
    mark "SKIP $VAR — repair marker missing"; post ":warning: WS1/WS2 skipped $VAR: repair marker missing."; continue
  fi
  mark "########## $VAR / $TAG ##########"
  # ---- WS2 (cheapest, model-free; s15 doubles as the WS4 coverage gate) ----
  run "s15_$VAR" "ws12_s15_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s15_localizability.py
  run "s16_$VAR" "ws12_s16_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s16_gradient_field.py
  [ -f "$OUT/localizability_report.json" ] && post ":world_map: $VAR WS2 done: $(python3 -c "
import json
l=json.load(open('$OUT/localizability_report.json'))
g=json.load(open('$OUT/gradient_report.json')) if __import__('os').path.exists('$OUT/gradient_report.json') else {}
nc=l.get('negative_control_summary',{})
xb=l.get('cross_backbone_grid_spearman',{})
print(f\"localizability null frac p<.05={nc.get('frac_p_lt_05')}; 3a-3b rho={l.get('equalized_vs_corrected_spearman')}; edges cells={g.get('n_edge_cells')}; xb-grid-rho={xb}\")" 2>/dev/null)"
  # ---- WS1 ------------------------------------------------------------------
  run "s17_$VAR" "ws12_s17_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s17_admin_units.py
  run "s18_$VAR" "ws12_s18_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s18_global_frame.py
  run "s19_$VAR" "ws12_s19_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s19_unit_geometry.py
  [ -f "$OUT/ws1_report.json" ] && post ":triangular_ruler: $VAR WS1 done: $(python3 -c "
import json; r=json.load(open('$OUT/ws1_report.json')); v=r['verdicts']
print(f\"units={r['units_kept']} | median TwoNN(n1000)={v.get('median_twonn_n1000'):.1f} curvature_gap={v.get('median_curvature_gap'):.1f} | nesting q<.05 frac={v.get('frac_parents_nesting_q05')} intersection_ratio={v.get('median_intersection_ratio')}\")" 2>/dev/null)"
  # ---- WS1/WS2 STL concordance across representation scales (s20) ----------
  # Needs s12's STL sidecar + the s18 frame; the s16/s15 components engage
  # opportunistically and skip gracefully if those outputs are absent.
  run "s20_$VAR" "ws12_s20_$VAR.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s20_stl_concordance.py
  [ -f "$OUT/stl_concordance_report.json" ] && post ":jigsaw: $VAR s20 STL concordance done: $(python3 -c "
import json; r=json.load(open('$OUT/stl_concordance_report.json'))
ps=r.get('partition_sweep',{}); gs=r.get('geometry_spectrum',{}); kp=r.get('knn_purity',{}); eb=r.get('edges_vs_boundaries',{})
r8=(gs.get('r8') or {}).get('eta2')
amis=' '.join(f\"{t}:{v['ami']:.3f}\" for t,v in sorted(ps.items()))
print(f\"AMI[{amis}] | eta2 r8={r8} full={r.get('eta2_full_native')} | knn-purity={kp.get('obs')} (null {kp.get('null_mean')}) | edge-lift={eb.get('lift')}\")" 2>/dev/null)"
done

mark "================= WS1+WS2 TIER-1 COMPLETE ================="
touch WS12_TIER1_DONE.marker
post ":tada: WS1+WS2 Tier-1 COMPLETE for all available backbones — localizability + gradient/edge rasters, per-unit geometry, nesting verdicts written. See ws1_report.json / localizability_report.json / gradient_report.json per variant."
