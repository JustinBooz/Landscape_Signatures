#!/usr/bin/bash
# Post-fix chain v2 (2026-09-05 02:05): s35 derive BOTH lattices at max_k 128 (Amendment 2 rule for 8x8;
# both K(0.8) hit the 64 ceiling) -> crosscheck -> score (once) -> REGION_AXES_DONE -> s36 -> s37.
set -u; R=/home/jubooz/landscape_signatures; cd $R
L=$R/v2_data/logs/post_sweep.log; Q=$R/v2_data/logs/gated_queue.log; S35LOG=$R/v2_data/logs/s35_region_axes.log
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
say(){ echo "[post-fix $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
gated(){ local need=$1 name=$2; shift 2
  systemd-run --user -p ManagedOOMPreference=avoid --unit "$name" --working-directory=$R /usr/bin/bash scripts/one_off/_gated_run.sh "$need" "$name" "$@" >>"$L" 2>&1
  say "launched $name (gate ${need}G)"; until /usr/bin/grep -q "^\[$name .*\] END rc=" "$Q"; do sleep 60; done
  rc=$(/usr/bin/grep "^\[$name .*\] END rc=" "$Q" | tail -1 | sed 's/.*rc=//'); say "$name END rc=$rc"; return "$rc"; }
gpu_pick(){ [ -f $R/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"; best=""; bestf=0   # the EMPTIEST card with >= 8 GB free
  for g in $GPUS; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -ge 8000 ] && [ "${f:-0}" -gt "$bestf" ] && { best=$g; bestf=$f; }; done; echo "$best"; }
cd $R/graph_pipeline; export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 CUDA_DEVICE_ORDER=PCI_BUS_ID
# derive resumes per lattice/variant; a transient CUDA fault (device-side assert seen 04:39 on an empty
# GPU 1, not reproducible on the same step) only costs the variant in flight -> retry, re-picking the card
rc=1
for try in 1 2 3 4; do
  for attempt in $(seq 1 300); do G=$(gpu_pick); [ -n "$G" ] && break; say "derive: no GPU with >= 8 GB — waiting 120 s"; sleep 120; done
  say "=== s35 derive --lattices 4,8 --max-k 128 (GPU $G, try $try) ==="
  S35_GPU=1 CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY s35_region_axes.py derive --lattices 4,8 --max-k 128 --ranks 64 128 256 >>"$S35LOG" 2>&1; rc=$?
  [ $rc -eq 0 ] && break; say "derive rc=$rc (try $try) — retrying in 120 s"; sleep 120
done
[ $rc -eq 0 ] || { say "ABORT: derive after 4 tries"; exit 4; }
for attempt in $(seq 1 300); do G=$(gpu_pick); [ -n "$G" ] && break; say "crosscheck: no GPU — waiting 120 s"; sleep 120; done
say "=== s35 crosscheck (GPU $G) ==="
S35_GPU=1 CUDA_VISIBLE_DEVICES=$G $PY s35_region_axes.py crosscheck --max-k 128 >>"$S35LOG" 2>&1 || say "WARNING: crosscheck rc!=0 (reported-only; continuing)"
cd $R
# s36 does not need the corpus axis scores -> run it first; the score stage waits for the user's storage
# decision (file v2_data/.s35_score_args holds the `score` arguments, e.g. "--dtype int8 --views4 vitl --variants raw")
gated 40 s36-region-sae /usr/bin/bash scripts/one_off/_run_s36_region_sae.sh || { say "ABORT: s36"; exit 6; }
until [ -f $R/v2_data/.s35_score_args ]; do say "score: waiting for the user's storage decision (v2_data/.s35_score_args)"; sleep 900; done
ARGS=$(cat $R/v2_data/.s35_score_args); cd $R/graph_pipeline
say "=== s35 score (corpus-wide) $ARGS ==="
CUDA_VISIBLE_DEVICES= $PY s35_region_axes.py score $ARGS >>"$S35LOG" 2>&1 || { say "ABORT: score"; exit 5; }
[ -f outputs_v2_vitl/region_axes/REGION_AXES_DONE.marker ] || { say "STOP: REGION_AXES_DONE.marker missing"; exit 5; }
cd $R
gated 40 s37-region-terms /usr/bin/bash scripts/one_off/_run_s37_region_terms.sh || { say "ABORT: s37"; exit 7; }
say "=== POST-FIX CHAIN DONE ==="
