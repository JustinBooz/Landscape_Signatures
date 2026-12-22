#!/usr/bin/bash
# Tail of the post-fix chain when the corpus axis scores need MORE THAN ONE invocation (split roots):
# each line of v2_data/.s35_score_args is one `s35 score` argument set; then s37. Launch after s36 ended
# (gate log END) and after stopping the post-fix chain unit that is parked in its decision-wait loop.
set -u; R=/home/jubooz/landscape_signatures; cd $R
L=$R/v2_data/logs/post_sweep.log; Q=$R/v2_data/logs/gated_queue.log; S35LOG=$R/v2_data/logs/s35_region_axes.log
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
say(){ echo "[post-score $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
gated(){ local need=$1 name=$2; shift 2
  systemd-run --user -p ManagedOOMPreference=avoid --unit "$name" --working-directory=$R /usr/bin/bash scripts/one_off/_gated_run.sh "$need" "$name" "$@" >>"$L" 2>&1
  say "launched $name (gate ${need}G)"; until /usr/bin/grep -q "^\[$name .*\] END rc=" "$Q"; do sleep 60; done
  rc=$(/usr/bin/grep "^\[$name .*\] END rc=" "$Q" | tail -1 | sed 's/.*rc=//'); say "$name END rc=$rc"; return "$rc"; }
until /usr/bin/grep -q "^\[s36-region-sae .*\] END rc=0" "$Q"; do say "waiting for s36 END rc=0"; sleep 600; done
cd $R/graph_pipeline; export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
while IFS= read -r ARGS; do
  [ -z "$ARGS" ] && continue
  say "=== s35 score $ARGS ==="
  CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py score $ARGS >>"$S35LOG" 2>&1 || { say "ABORT: score ($ARGS)"; exit 5; }
done < $R/v2_data/.s35_score_args_split
[ -f outputs_v2_vitl/region_axes/REGION_AXES_DONE.marker ] || { say "STOP: REGION_AXES_DONE.marker missing"; exit 5; }
cd $R
gated 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh || { say "ABORT: s37"; exit 7; }
say "=== POST-SCORE TAIL DONE ==="
