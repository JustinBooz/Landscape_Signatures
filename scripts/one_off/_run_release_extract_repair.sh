#!/usr/bin/env bash
# Parents whose archive was marked done before the 11:15 crash but whose files were lost with the unflushed page cache:
# drop those archives from the readers' progress, re-read them, re-finalize; then rebuild the views and run one more
# uid-skip caption pass on the subset (after the running subset chain has finished).
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID P2_SUBSET=poles256
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927 CAPTION_STORE_P2=$PWD/v2_data/caption_campaign/targeted/release_20260927_p2
exec >> v2_data/logs/release_extract.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while systemctl --user is-active --quiet release-extract-verify-20260927.service; do sleep 60; done
echo "repair start $(date -Is)"
"$PY" - <<'PYEOF'
import os,json
from pathlib import Path
import pandas as pd
S=Path(os.environ['CAPTION_STORE']);par=pd.read_parquet(S/'parents.parquet');have={f.name[:-4] for f in os.scandir(S/'images')}
miss=par[~par.image_uid.isin(have)];arch=set(miss.embedding_file);print('parents missing on disk',len(miss),'archives to re-read',len(arch),flush=True)
for pf in S.glob('extract_progress_w*.json'):
    d=json.loads(pf.read_text());d['archives']=[a for a in d['archives'] if a not in arch];pf.write_text(json.dumps(d))
json.dump(dict(missing_parents=int(len(miss)),archives=sorted(arch)),open(S/'repair.json','w'))
PYEOF
pids=(); for i in 0 1 2; do "$PY" scripts/one_off/release_extract_images.py worker --worker $i --workers 3 & pids+=("$!"); sleep 5; done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" scripts/one_off/release_extract_images.py finalize
echo "repair extraction complete $(date -Is)"
while systemctl --user is-active --quiet release-captions-p2-subset-20260927.service; do sleep 120; done
export CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927
bash scripts/one_off/_gated_run.sh 10 release-views-2 "$PY" scripts/one_off/release_caption_views.py views
bash scripts/one_off/_gated_run.sh 10 release-region-windows-2 "$PY" scripts/one_off/release_caption_views.py region-windows
"$PY" scripts/one_off/release_caption_views.py finalize
rm -f $CAPTION_STORE_P2/captions/arm-empty_gemma4.DONE.json $CAPTION_STORE_P2/TARGETED_CAPTIONS_DONE.marker
export CAPTION_STORE=$CAPTION_STORE_P2 CAPTION_NOTIFY=0 SERVE_LANE_PREPROCESS=whole
bash scripts/one_off/_gated_run.sh 45 release-captions-p2-repair env MODELS=gemma4 CONC=6 bash scripts/one_off/_run_targeted_captions.sh
echo "release captions p2 done (after repair) $(date -Is)"
