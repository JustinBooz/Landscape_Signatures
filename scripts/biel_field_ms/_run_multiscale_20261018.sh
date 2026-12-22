#!/usr/bin/env bash
# Biel observed-territory multiscale field: SUBSTANTIVE local run (engineering generation 2026-10-18). NOT EXECUTED: left for review.
#   bash scripts/biel_field_ms/_run_multiscale_20261018.sh A      lane A: inputs, ladder, capture folds 0 / 2, region fold 3 (stress test)
#   bash scripts/biel_field_ms/_run_multiscale_20261018.sh B      lane B: capture folds 1 / 3 / 4, descriptive fields + export + examples
# Per protocol: atoms -> core fits (neighbour = primary; multires, blind, fourier = atom-field comparators) -> diagnostics on capture fold 0
# and region fold 3 (neighbour_reassigned, multires_obs, multires_reassigned, multires_zgeom_detached, multires_zgeom_control) -> full evaluation. Every stage is resumable (completed atoms /
# fits / evaluation parts are skipped, bindings verified), retried up to 3 times (transient faults resume), and on a GPU lane owns its card
# by the shared UUID flock + a live busy check. Device per lane: DEVICE=cuda with CARD=<uuid> (default), or DEVICE=cpu (CPU-only plan).
# Refuses to start while a campaign-2 unit is active (the extension never takes the campaign's cards). Each lane enters the memory gate.
set -u
LANE=${1:?lane: A | B}; R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; OUT=$R/v2_data/biel_field_multiscale_20261018; REC=$R/config/biel_field_ms_recipe_20261018.json
U4090=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310; U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef; DEVICE=${DEVICE:-cuda}
case $LANE in A) CARD=${CARD:-$U4090};; B) CARD=${CARD:-$U5090};; *) echo "lane A | B" >&2; exit 2;; esac
mkdir -p $OUT/logs; LOG=$OUT/logs/lane_$LANE.log; DEADLINE_H=${DEADLINE_H:-72}; T0=$(date +%s)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore
if [ "$DEVICE" = cuda ]; then export CUDA_VISIBLE_DEVICES=$CARD; else export CUDA_VISIBLE_DEVICES=; fi
say(){ echo "[ms/$LANE $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
elapsed_h(){ echo $(( ( $(date +%s) - T0 ) / 3600 )); }
own_card(){ [ "$DEVICE" = cuda ] || return 0; exec 8>"$R/v2_data/.biel_field_gpu_${CARD}.lock"; flock -w 14400 8 || { say "could not own card $CARD within 4 h"; return 2; }
            if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$CARD"; then say "card $CARD busy"; flock -u 8; return 2; fi; }
release_card(){ [ "$DEVICE" = cuda ] && flock -u 8 2>/dev/null; return 0; }
stage(){ local a rc; for a in 1 2 3; do
           [ "$(elapsed_h)" -lt "$DEADLINE_H" ] || { say "deadline ($DEADLINE_H h) reached before: $*"; return 3; }
           if own_card; then say "start (attempt $a): $*"; $PY -u scripts/biel_field_ms/biel_field_ms.py "$@" --recipe $REC --out $OUT --device $DEVICE >> $LOG 2>&1; rc=$?; release_card; say "rc=$rc: $*"; [ $rc = 0 ] && return 0; fi
           sleep 90; done; say "FAILED 3 attempts: $*"; return 1; }
protocol(){ local p=$1; shift; local v
  stage atoms --protocol $p || return 1
  for v in neighbour multires blind fourier "$@"; do stage fit --protocol $p --variant $v || say "fit $v on $p failed (continuing; the evaluation reports it absent)"; done
  stage evaluate --protocol $p || return 1; }
lane(){
  for u in biel-field-campaign2-4090 biel-field-campaign2-5090 biel-field-campaign2-4090r; do systemctl --user is-active --quiet $u.service && { say "refused: campaign-2 unit $u is active"; exit 2; }; done
  say "lane $LANE start (device $DEVICE${CUDA_VISIBLE_DEVICES:+ card $CUDA_VISIBLE_DEVICES}; deadline $DEADLINE_H h)"; DIAG="neighbour_reassigned multires_obs multires_reassigned multires_zgeom_detached multires_zgeom_control"
  if [ $LANE = A ]; then
    DEVICE_SAVED=$DEVICE; stage inputs || exit 1; stage ladder || exit 1
    protocol capture_fold:0 $DIAG; protocol region_fold:3 $DIAG; protocol capture_fold:2
  else
    until [ -f $OUT/inputs/identity.json ]; do sleep 60; done   # lane A writes the input identity (and the capture-time sidecar) first
    protocol capture_fold:1; protocol capture_fold:3; protocol capture_fold:4; protocol descriptive
    stage export --protocol descriptive --variant multires --export-name descriptive__multires && stage examples --export-name descriptive__multires
  fi
  touch $OUT/logs/lane_$LANE.done; say "LANE $LANE DONE ($(elapsed_h) h)"
  if [ -f $OUT/logs/lane_A.done ] && [ -f $OUT/logs/lane_B.done ]; then
    $PY scripts/biel_field_ms/write_receipt_ms_20261018.py --out $OUT >> $LOG 2>&1 && $PY scripts/biel_field_ms/report_tables_ms_20261018.py --out $OUT > $OUT/report_tables.md 2>> $LOG && say "receipt + report tables written"
  fi; }
case ${2:-outer} in
  __inner) lane ;;
  outer)   exec bash scripts/one_off/_gated_run.sh 24 biel-field-ms-lane$LANE bash "$0" $LANE __inner ;;
esac
