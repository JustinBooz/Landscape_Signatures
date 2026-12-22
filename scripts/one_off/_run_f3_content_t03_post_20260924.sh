#!/usr/bin/env bash
# Characterize the stricter 0.03 tunnel-exposure F3 sensitivity fit.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export F3_LANDSCAPE_BASE=$R/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_content_t03_n05_20260924
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=10
cd "$R"
while :; do
  state=$(systemctl --user show f3-landscape-content-t03-fit-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
done
test "$(systemctl --user show f3-landscape-content-t03-fit-20260924.service -p Result --value)" = success
"$PY" - <<'PY'
import json,os
from pathlib import Path
p=Path(os.environ['F3_LANDSCAPE_BASE'])/'iso/complete.json'
assert json.loads(p.read_text())['complete']
PY
bash scripts/one_off/_gated_run.sh 8 f3-content-t03-score "$PY" scripts/one_off/score_f3_landscape_panel.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-content-t03-terms "$PY" scripts/one_off/f3_landscape_terms.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-content-t03-photos "$PY" scripts/one_off/render_f3_landscape_photographs.py --arm iso
echo 'T03 F3 sensitivity photo package complete'
