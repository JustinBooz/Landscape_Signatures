#!/usr/bin/env bash
# Start corrected primary F3-L characterization as soon as its fit is attested.
set -euo pipefail
R=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
BASE=$R/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924
cd "$R"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SETTLE_S=10
while [[ ! -f "$BASE/iso/complete.json" ]]; do
  state=$(systemctl --user show f3-landscape-recovery-20260924.service -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 30;; *) echo "Primary F3 fit ended without receipt" >&2; exit 1;; esac
done
"$PY" - <<'PY'
import json
from pathlib import Path
p=Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso/complete.json')
assert json.loads(p.read_text())['complete']
PY
bash scripts/one_off/_gated_run.sh 8 f3-iso-early-score "$PY" scripts/one_off/score_f3_landscape_panel.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-iso-early-probes "$PY" scripts/one_off/f3_landscape_caption_probes.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-iso-early-terms "$PY" scripts/one_off/f3_landscape_terms.py --arm iso
bash scripts/one_off/_gated_run.sh 4 f3-iso-early-photos "$PY" scripts/one_off/render_f3_landscape_photographs.py --arm iso
echo 'Corrected primary F3-L numerical and photo characterization complete'
