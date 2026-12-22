#!/usr/bin/env bash
# Characterize the first scene-eligible F3 primary as soon as its fit completes.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export F3_LANDSCAPE_BASE=$R/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=10
cd "$R"
while :; do
  state=$(systemctl --user show f3-landscape-content-fit-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show f3-landscape-content-fit-20260924.service -p Result --value)" = success
"$PY" - <<'PY'
import json,os
from pathlib import Path
p=Path(os.environ['F3_LANDSCAPE_BASE'])/'iso/complete.json'
assert json.loads(p.read_text())['complete']
PY
bash scripts/one_off/_gated_run.sh 8 f3-content-score "$PY" scripts/one_off/score_f3_landscape_panel.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-content-terms "$PY" scripts/one_off/f3_landscape_terms.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-content-photos "$PY" scripts/one_off/render_f3_landscape_photographs.py --arm iso
echo 'Content-eligible F3 primary photo package complete'
