#!/usr/bin/env bash
# Recipe v3 (registration Addendum 12, fit (a)): certification fit on the 30,000 development rows, its design read-outs and the
# untrained control, then a full-bundle speed probe for the full fit's GPU-hours estimate. Card 1 (4090), only between geography worker
# fits (user 2026-10-12 12:57): each hold waits for a fit boundary, stops the worker, and lasts at most HOLD_MIN minutes; the fit then
# checkpoints (SIGUSR1, exit 75), the worker is relaunched with its recorded properties, and the next boundary resumes the fit.
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUTD=$PMO/v3_dev_cert_20261012; OUTT=$PMO/v3_full_timing_20261012; LOG=$R/v2_data/logs/biel_v3_20261012.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GU=mlaxes-local2048-local-worker-20261010; GLOG=$R/v2_data/logs/mlaxes_local2048_local_worker_20261010.log; HOLD_MIN=${HOLD_MIN:-75}; NEED_GB=${NEED_GB:-20}
say(){ echo "[v3cert $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore
HELD=0
relaunch(){ # the geography worker exactly as launched (unit properties read 2026-10-12 12:59: MemoryMax 60 GiB, OOMScoreAdjust 500, output appended to its log)
  [ $HELD = 1 ] || return 0; HELD=0
  systemctl --user reset-failed $GU 2>/dev/null
  systemd-run --user --unit=$GU -p WorkingDirectory=$R -p MemoryMax=64424509440 -p OOMScoreAdjust=500 \
    -p StandardOutput=append:$GLOG -p StandardError=append:$GLOG /bin/bash scripts/one_off/_run_mlaxes_local2048_local_worker_20261010.sh
  say "geography worker relaunched (rc=$?)"
}
trap relaunch EXIT; trap 'exit 143' TERM INT
hold(){
  while systemctl --user is-active --quiet biel-pool-heads-4090-20261012 && ! /usr/bin/grep -q "card 1 work done" <(/usr/bin/grep pool4090 $R/v2_data/logs/biel_s2.log); do sleep 30; done
  sleep 60   # a relaunched worker writes its first lines before its first fit
  local n0; n0=$(/usr/bin/grep -c "converged" $GLOG); say "waiting for a geography worker fit boundary (converged lines now $n0)"
  while systemctl --user is-active --quiet $GU && [ "$(/usr/bin/grep -c "converged" $GLOG)" -le "$n0" ]; do sleep 5; done
  [ -n "$(systemctl --user list-units --type=service --state=active --no-legend | awk '{print $1}' | /usr/bin/grep -E '^mlaxes-' | /usr/bin/grep -v "^$GU")" ] && say "note: other geography units active: $(systemctl --user list-units --type=service --state=active --no-legend | awk '{print $1}' | /usr/bin/grep -E '^mlaxes-' | tr '\n' ' ')"
  if systemctl --user is-active --quiet $GU; then say "boundary: $(/usr/bin/grep "converged" $GLOG | tail -n 1 | cut -c1-150)"; HELD=1; systemctl --user stop $GU; say "geography worker held (unit stopped)"
  else say "geography worker unit not active: card 1 used without stopping anything"; fi
  # gate on the card itself, never on a unit being inactive (2026-10-12: the held unit had been replaced by its owner): >= NEED_GB free
  until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $((NEED_GB * 1024)) ]; do say "card 1 has $(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) MiB free; waiting for ${NEED_GB} GB"; sleep 300; done
}
capped(){ # run a command; SIGUSR1 at the hold limit (the fit checkpoints at the next batch and exits 75)
  "$@" >> "$LOG" 2>&1 & local pid=$!; ( sleep $((HOLD_MIN * 60)); kill -USR1 $pid 2>/dev/null ) & local tp=$!
  wait $pid; local rc=$?; kill $tp 2>/dev/null; return $rc
}
cd $PM; export CUDA_VISIBLE_DEVICES=1
while [ ! -f $OUTD/full_model.pt ]; do
  hold; say "dev certification fit: start or resume (cap ${HOLD_MIN} min this hold)"
  capped $PY -u eval3/train3.py dev --out $OUTD --device cuda --workers 6; rc=$?; say "dev fit rc=$rc"
  if [ $rc = 0 ]; then break; fi
  relaunch; [ $rc = 75 ] || { say "dev fit FAILED (rc=$rc); stopping"; exit 1; }
done
[ $HELD = 1 ] || hold
say "design read-outs (trained, then the untrained control)"
$PY -u eval3/evaluate3.py dev --run $OUTD --device cuda >> "$LOG" 2>&1; say "read-outs rc=$?"
$PY -u eval3/evaluate3.py dev --run $OUTD --device cuda --untrained >> "$LOG" 2>&1; say "untrained control rc=$?"
say "full-bundle speed probe (300 training + 300 validation batches)"
$PY -u eval3/train3.py full --out $OUTT --device cuda --workers 6 --timing 300 >> "$LOG" 2>&1; say "speed probe rc=$?"
relaunch
say "V3 CERTIFICATION DONE"
