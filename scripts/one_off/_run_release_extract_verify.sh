#!/usr/bin/env bash
# After the extraction ends: verify every parent JPEG opens (a file written at the 11:15 crash was not a JPEG);
# corrupt files are deleted, their archives dropped from the readers' progress, the readers rerun, and the report rewritten.
set -uo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" CAPTION_STORE=$PWD/v2_data/caption_campaign/targeted/release_20260927
exec >> v2_data/logs/release_extract.log 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
while systemctl --user is-active --quiet release-extract-20260927.service; do sleep 60; done
rm -f $CAPTION_STORE/extract_report.json
echo "verify start $(date -Is)"
"$PY" - <<'PYEOF'
import os,json
from pathlib import Path
from PIL import Image
import pandas as pd
S=Path(os.environ['CAPTION_STORE']);par=pd.read_parquet(S/'parents.parquet').set_index('image_uid');bad=[]
for f in os.scandir(S/'images'):
    try:
        with Image.open(f.path) as im:im.verify()
    except Exception:bad.append(f.name[:-4])
print('verified',len(os.listdir(S/'images')),'corrupt',len(bad),bad[:5],flush=True)
if bad:
    arch={par.loc[u,'embedding_file'] for u in bad if u in par.index}
    for u in bad:(S/'images'/f'{u}.jpg').unlink(missing_ok=True)
    for pf in S.glob('extract_progress_w*.json'):
        d=json.loads(pf.read_text());d['archives']=[a for a in d['archives'] if a not in arch];pf.write_text(json.dumps(d))
    print('archives to re-read',len(arch),flush=True)
json.dump(dict(corrupt=bad),open(S/'verify.json','w'))
PYEOF
if [[ $($PY -c "import json;print(len(json.load(open('$CAPTION_STORE/verify.json'))['corrupt']))") -gt 0 ]]; then
  pids=(); for i in 0 1 2; do "$PY" scripts/one_off/release_extract_images.py worker --worker $i --workers 3 & pids+=("$!"); sleep 5; done
  for p in "${pids[@]}"; do wait "$p"; done
fi
"$PY" scripts/one_off/release_extract_images.py finalize
echo "verify complete $(date -Is)"
