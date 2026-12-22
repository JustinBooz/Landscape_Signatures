#!/usr/bin/env bash
# Recipe v3 (registration Addendum 12, fit (a)) after geography finishes (user 2026-10-12 17:23: "just wait for geography to finish").
# Nothing is stopped or held. Starts only when no geography unit (mlaxes-*) has been active and a card has had >= NEED_GB free for two
# consecutive checks 5 minutes apart; prefers card 1 (4090; card 0 is the display GPU). Then: certification fit on the 30,000 development
# rows (checkpoint resume: a rerun of this driver continues it), design read-outs, the untrained control, the full-bundle speed probe.
# The full-data fit is NOT started here: its card hours go to the user first.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUTD=$PMO/v3_dev_cert_20261012; OUTT=$PMO/v3_full_timing_20261012; LOG=$R/v2_data/logs/biel_v3_20261012.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
NEED_GB=${NEED_GB:-20}
say(){ echo "[v3after $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
geo_active(){ systemctl --user list-units --type=service --state=active --no-legend | awk '{print $1}' | /usr/bin/grep -E '^mlaxes-' | tr '\n' ' '; }
free_card(){ for c in 1 0; do [ "$(nvidia-smi -i $c --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $((NEED_GB * 1024)) ] && { echo $c; return; }; done; echo none; }
ok=0; last=''
until [ $ok -ge 2 ]; do
  g=$(geo_active); c=$(free_card)
  if [ -z "$g" ] && [ "$c" != none ]; then ok=$((ok + 1)); else ok=0; fi
  st="geography units: ${g:-none}; free card: $c"; [ "$st" != "$last" ] && say "waiting: $st"; last=$st
  [ $ok -ge 2 ] || sleep 300
done
CARD=$(free_card); export CUDA_VISIBLE_DEVICES=$CARD; say "geography finished; card $CARD free (>= ${NEED_GB} GB) for two checks: certification starts"
cd $PM
if [ ! -f $OUTD/full_model.pt ]; then
  $PY -u eval3/train3.py dev --out $OUTD --device cuda --workers 6 >> "$LOG" 2>&1; rc=$?; say "dev certification fit rc=$rc"
  [ $rc = 0 ] || { say "V3 CERTIFICATION FAILED at the fit (rc=$rc); rerunning this driver resumes from the last checkpoint"; exit 1; }
fi
$PY -u eval3/evaluate3.py dev --run $OUTD --device cuda >> "$LOG" 2>&1; r1=$?; say "design read-outs rc=$r1"
$PY -u eval3/evaluate3.py dev --run $OUTD --device cuda --untrained >> "$LOG" 2>&1; r2=$?; say "untrained control rc=$r2"
$PY -u eval3/train3.py full --out $OUTT --device cuda --workers 6 --timing 300 >> "$LOG" 2>&1; r3=$?; say "full-bundle speed probe rc=$r3"
say "V3 CERTIFICATION DONE (read-outs $r1, control $r2, speed probe $r3)"
