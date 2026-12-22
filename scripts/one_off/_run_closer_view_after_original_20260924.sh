#!/usr/bin/bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
while systemctl --user is-active --quiet full-capture-photo-overlap-20260924.service; do sleep 30; done
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/full_capture_crossings_20260924/photographic_overlap/complete.json')
r=json.loads(p.read_text());assert r['rectangles']==64 and r['images_selected']==256
PY
exec env SETTLE_S=10 bash scripts/one_off/_gated_run.sh 5 closer-view-photo-overlap nice -n 10 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/audit_closer_view_photographs.py run
