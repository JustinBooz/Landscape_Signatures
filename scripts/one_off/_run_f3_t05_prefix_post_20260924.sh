#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export F3_LANDSCAPE_BASE=$R/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_content_t05_prefix5_20260924
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=10
cd "$R"
while :; do
  state=$(systemctl --user show f3-t05-prefix5-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show f3-t05-prefix5-20260924.service -p Result --value)" = success
"$PY" - <<'PY'
import json,os
from pathlib import Path
p=Path(os.environ['F3_LANDSCAPE_BASE'])/'iso/complete.json'
x=json.loads(p.read_text())
assert x['complete'] and x['bounded_prefix']==5 and x['full_numerical_k_unknown']
PY
bash scripts/one_off/_gated_run.sh 8 f3-t05-prefix-score "$PY" scripts/one_off/score_f3_landscape_panel.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-t05-prefix-terms "$PY" scripts/one_off/f3_landscape_terms.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-t05-prefix-photos "$PY" scripts/one_off/render_f3_landscape_photographs.py --arm iso
echo 'Bounded t05 prefix photo package complete; full numerical K remains unknown here.'
