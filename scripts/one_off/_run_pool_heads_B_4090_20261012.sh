#!/usr/bin/env bash
# Pooled-code formation on arm B (registration Addendum 8 + 10), on card 1 (4090) between geography worker fits (user 2026-10-12 12:57).
# 1. Wait for the geography worker to finish a fit (a new "converged" line in its log), then stop its unit; the next fit has just begun.
# 2. P4s (content pathway + four-head pooling; the run with the registered rule), then P4 (pooling alone), each: training -> post-hoc stages.
# 3. Relaunch the geography worker unit with its recorded properties (always, via the EXIT trap, if this script stopped it).
# 4. CPU: common targets + contrast over B_S1b, B_S2b, B_P4, B_P4s in every ordered pair.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_s2.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930
GU=mlaxes-local2048-local-worker-20261010; GLOG=$R/v2_data/logs/mlaxes_local2048_local_worker_20261010.log
say(){ echo "[pool4090 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=(--root $ROOTDIR --tokens $TB --city biel --seed 20260930 --epochs 200 --population city --rows-file $ROWS --device cuda --holdouts "" --stop-rule v2 --patience 8 --min-delta 1e-3)
HELD=0
relaunch(){ # the geography worker exactly as it was launched (unit properties read 2026-10-12 12:59: MemoryMax 60 GiB, OOMScoreAdjust 500, output appended to its log)
  [ $HELD = 1 ] || return 0; HELD=0
  systemctl --user reset-failed $GU 2>/dev/null
  systemd-run --user --unit=$GU -p WorkingDirectory=$R -p MemoryMax=64424509440 -p OOMScoreAdjust=500 \
    -p StandardOutput=append:$GLOG -p StandardError=append:$GLOG /bin/bash scripts/one_off/_run_mlaxes_local2048_local_worker_20261010.sh
  say "geography worker relaunched (rc=$?)"
}
trap relaunch EXIT; trap 'exit 143' TERM INT
variant(){ # tag extra flags...
  local tag=$1; shift; local run=$PMO/${tag}_biel_B_20261002
  if [ ! -f $run/main/summary.json ]; then
    say "$tag arm B on card 1: training ($*)"; ( cd $PM && $PY -u -m eval2.run_experiment2 "${BASE[@]}" --out $run "$@" --conditions full --refit-heads --skip-dictionaries >> "$LOG" 2>&1 ); local rc=$?; say "$tag arm B training rc=$rc"; [ $rc = 0 ] || return 1
  fi
  for st in relations-only stage-probes grad-audit provider-code patterns-groups; do
    say "$tag arm B: $st"; ( cd $PM && $PY -u -m eval2.run_experiment2 "${BASE[@]}" --out $run "$@" --$st --accept-code-change "pooling variant post-hoc evaluation stages" >> "$LOG" 2>&1 ) || say "$tag arm B: $st rc!=0"
  done
}
if [ ! -f $PMO/p4s_biel_B_20261002/main/summary.json ] || [ ! -f $PMO/p4_biel_B_20261002/main/summary.json ]; then
  n0=$(/usr/bin/grep -c "converged" $GLOG); say "waiting for a geography worker fit boundary (converged lines now $n0)"
  while systemctl --user is-active --quiet $GU && [ "$(/usr/bin/grep -c "converged" $GLOG)" -le "$n0" ]; do sleep 5; done
  if systemctl --user is-active --quiet $GU; then
    say "boundary: $(/usr/bin/grep "converged" $GLOG | tail -n 1 | cut -c1-160)"; HELD=1; systemctl --user stop $GU; say "geography worker held (unit stopped)"
  else say "geography worker unit not active: card 1 used without stopping anything"; fi
  for i in $(seq 60); do [ "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 5; done
  export CUDA_VISIBLE_DEVICES=1
  variant p4s --arch content_skip,pool_heads=4; r1=$?
  variant p4 --arch pool_heads=4; r2=$?
  say "card 1 work done (p4s rc=$r1, p4 rc=$r2)"; relaunch
fi
export CUDA_VISIBLE_DEVICES=""
until [ "$(free -g | awk 'NR==2{print $7}')" -ge 55 ]; do sleep 120; done
say "common targets + contrast over B_S1b, B_S2b, B_P4, B_P4s"
( cd $PM && OMP_NUM_THREADS=8 $PY -m eval2.common_targets --root $ROOTDIR --tokens8 $TA --rows-file $ROWS --native-store $OUT/tokens --out $PMO/arm_contrast_pool_B_common_targets_20261002.json --arm B_S1b=$PMO/s1b_biel_B_20261002:$TB --arm B_S2b=$PMO/s2b_biel_B_20261002:$TB --arm B_P4=$PMO/p4_biel_B_20261002:$TB --arm B_P4s=$PMO/p4s_biel_B_20261002:$TB --device cpu >> "$LOG" 2>&1 ); c1=$?; say "common targets rc=$c1"
( cd $PM && $PY -m eval2.arm_contrast --arm B_S1b=$PMO/s1b_biel_B_20261002 --arm B_S2b=$PMO/s2b_biel_B_20261002 --arm B_P4=$PMO/p4_biel_B_20261002 --arm B_P4s=$PMO/p4s_biel_B_20261002 --common $PMO/arm_contrast_pool_B_common_targets_20261002.json --out $R/v2/arm_contrast_pool_B_20261002 >> "$LOG" 2>&1 ); c2=$?; say "contrast rc=$c2"
say "POOLING TEST DONE (common $c1, contrast $c2)"
