#!/bin/bash
set -u; cd "$(dirname "$0")"; source ../.env 2>/dev/null
ALIGN="$PWD/outputs/cross_variant_alignment.parquet"; C=/home/jubooz/anaconda3/condabin/conda
log(){ echo "[s07l-now $(date '+%F %T')] $*" | tee -a s07l_now.log; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p; p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1"); curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
CJ=outputs/geometry_concordance_native4096_vs_pca512.json
if [ -s "$CJ" ]; then log "ceil_7b skip (output exists: $CJ)"; else
log "ceil_7b start"
LANDSCAPE_VARIANT=7b ionice -c2 -n6 nice -n12 $C run --no-capture-output -n baukultur_vpr \
  python s07l_geometry_concordance.py --variant-a 7b --tag-a native4096 --variant-b 7b --tag-b pca512 \
  > vjepa2_s07l_ceiling_7b.log 2>&1; log "ceil_7b rc=$?"
fi
CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=7b ionice -c2 -n6 nice -n12 $C run --no-capture-output -n baukultur_vpr \
  python s07l_geometry_concordance.py --variant-a 7b --tag-a native4096 --variant-b vith16plus --tag-b native1280 --alignment "$ALIGN" \
  > vjepa2_s07l_7b_vs_vith.log 2>&1; rc=$?; log "full cross rc=$rc"
GJ=outputs/geometry_concordance_7b-native4096_vs_vith16plus-native1280.json
[ $rc -eq 0 ] && [ -f "$GJ" ] && post ":triangular_ruler: FULL geometry 7b<->vith done: $(python3 -c "import json;r=json.load(open('$GJ'));p=r.get('partition',{});print(f\"CKA(deb)={r['cka_linear_debiased']:.3f} kNN-J@100(twinfree)={r.get('knn_jaccard_mean_twinfree',float('nan')):.3f} | AMI={p.get('ami_corrected',float('nan')):.3f}\")" 2>/dev/null)"
log "DONE"; touch S07L_RETRY_DONE.marker
