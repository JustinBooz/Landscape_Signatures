#!/usr/bin/env bash
# Release §1 phase 2, principled subset (user 2026-09-27 12:2x): identity check on the parents already extracted (GPU 0),
# views for them, region windows, p2 store restricted to P2_SUBSET=poles256, Gemma-4 lane on GPU 0; then, once the
# extraction has finished, a top-up pass builds the remaining subset views and the lane resumes by uid-skip.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 SETTLE_S=60 CUDA_DEVICE_ORDER=PCI_BUS_ID P2_SUBSET=poles256
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927 CAPTION_STORE_P2=$PWD/v2_data/caption_campaign/targeted/release_20260927_p2
exec >> v2_data/logs/release_captions.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
echo "p2 subset chain start $(date -Is)"
manifest(){ "$PY" - <<'PYEOF'
import pandas as pd,os
S=os.environ['CAPTION_STORE'];p=pd.read_parquet(f'{S}/parents.parquet');have={f[:-4] for f in os.listdir(f'{S}/images')}
m=p[p.image_uid.isin(have)].copy();m['row']=m.original_global_index.astype(int);m['image_path']=[f'{S}/images/{u}.jpg' for u in m.image_uid]
m['extracted']=True;m['in_campaign']=True;m.to_parquet(f'{S}/images_manifest.parquet',index=False);print('parents manifest',len(m))
PYEOF
}
if ! [[ -s $CAPTION_STORE/identity_check.json ]]; then
  manifest
  ( cd graph_pipeline && env LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 CUDA_VISIBLE_DEVICES=0 bash ../scripts/one_off/_gated_run.sh 45 release-parents-identity "$PY" s30_identity_check.py ) || echo "identity check crashed $(date -Is)"
fi
python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$CAPTION_STORE/identity_check.json" || { echo "FAILED: parents identity check did not pass $(date -Is)"; exit 1; }
echo "p2 chain: identity PASS $(date -Is)"
build(){
  bash scripts/one_off/_gated_run.sh 10 release-views "$PY" scripts/one_off/release_caption_views.py views || { echo "FAILED views $(date -Is)"; exit 1; }
  bash scripts/one_off/_gated_run.sh 10 release-region-windows "$PY" scripts/one_off/release_caption_views.py region-windows || { echo "FAILED region windows $(date -Is)"; exit 1; }
  "$PY" scripts/one_off/release_caption_views.py finalize || { echo "FAILED finalize $(date -Is)"; exit 1; }
  echo "p2 store ready (subset $P2_SUBSET) $(date -Is)"
}
build
export CAPTION_STORE=$CAPTION_STORE_P2 CAPTION_NOTIFY=0 SERVE_LANE_PREPROCESS=whole
bash scripts/one_off/_gated_run.sh 45 release-captions-p2 env MODELS=gemma4 CONC=6 bash scripts/one_off/_run_targeted_captions.sh
echo "release captions p2 (first pass) done $(date -Is)"
# top-up with the parents extracted after the first build
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927
until [[ -s $CAPTION_STORE/extract_report.json ]]; do sleep 120; done
rm -f $CAPTION_STORE_P2/captions/arm-empty_gemma4.DONE.json $CAPTION_STORE_P2/TARGETED_CAPTIONS_DONE.marker
build
export CAPTION_STORE=$CAPTION_STORE_P2
bash scripts/one_off/_gated_run.sh 45 release-captions-p2-topup env MODELS=gemma4 CONC=6 bash scripts/one_off/_run_targeted_captions.sh
echo "release captions p2 done $(date -Is)"
