#!/usr/bin/bash
# d1f boundary repair chain (Codex d1-boundary-20261026T0747Z): (1) re-bind the inventory receipt to the current code identity in a scratch root and
# adopt it only when every output is byte-identical to the live tables; (2) run the d1f camera stage: bound-runtime features for the positively
# admitted population only (the d1e cache is retired unread by the producer). CPU only; the admitted teacher extraction unit is untouched.
set -u
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; REPO=/home/jubooz/landscape_signatures; W=$REPO/v2_data/predictive_landscape_data_20261026
B=/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026; LOGI=$W/logs/d1f_inventory_rebind.log; LOGC=$W/logs/d1f_camera.log
cd $REPO || exit 2
echo "$(date -Is) rebind start" > $LOGI
rm -rf $B/d1a_rebind
env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $W/data_recipe_d1a.json --out $B/d1a_rebind inventory --workers 4 >> $LOGI 2>&1; rc=$?
echo "inventory rc $rc" >> $LOGI
[ $rc -eq 0 ] || { echo "rebind failed" >> $LOGI; exit 3; }
for f in later_records.parquet later_panoramas.parquet anchors.parquet; do
  a=$(sha256sum $B/d1a/inventory/$f | cut -c1-64); b=$(sha256sum $B/d1a_rebind/inventory/$f | cut -c1-64)
  [ "$a" = "$b" ] || { echo "REFUSED: $f differs ($a vs $b)" >> $LOGI; exit 4; }
  echo "identical $f $a" >> $LOGI
done
cp -p $B/d1a_rebind/inventory/inventory.json $B/d1a/inventory/inventory.json && echo "receipt adopted $(date -Is)" >> $LOGI
$P - >> $LOGI 2>&1 <<'EOF'
import sys; sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane'); from encounter_data import common as CO; import json
from pathlib import Path; d = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026/d1a/inventory'); inv = json.load(open(d / 'inventory.json'))
print('stage_complete:', CO.stage_complete(d, 'inventory', inv['recipe_sha256'], inv['receipt']['inputs'], print) is not None)
EOF
echo "$(date -Is) camera d1f start" > $LOGC
env OMP_NUM_THREADS=4 $P scripts/encounter_data/run_encounter_data.py --recipe $W/data_recipe_d1f.json --out $B/d1a camera --workers 4 >> $LOGC 2>&1; rc=$?
echo "camera rc $rc" >> $LOGC
exit $rc
