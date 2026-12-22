#!/usr/bin/env bash
# Bounded real-row certification of the joint field (engineering only; every fit is epoch-capped and labelled bounded; nothing here can serve
# production). Fold 3 at production shape: pairs, lambda, adapter pretraining, the four arm-B grid weights, weight selection, C_b, C_f, C,
# a bounded-row evaluation; then the descriptive protocol for the export path. Card stages go through _bounded_gpu_jf.sh (shared card lock,
# occupancy and memory admission, GPU ledger); CPU stages run in this unit. Each step logs '== <time> <step> rc=<rc>' and '   wall <s> s'.
#   systemd-run --user --unit=biel-jf-r1-bounded --collect -p ManagedOOMPreference=avoid -p MemoryMax=64G -p OOMScoreAdjust=500 \
#       bash scripts/biel_field_jf/run_bounded_jf.sh <out> <card 5090|4090|cpu> <steps: fold3 | descriptive | all | smoke>
# card cpu: every step on the CPU (a correctness pass on real rows while both cards are owned by another lane; its timings are CPU timings)
# smoke: fold 3 lambda, pretraining and one grid weight only
set -u
R=/home/jubooz/landscape_signatures; OUT=${1:?out}; CARDN=${2:-5090}; WHAT=${3:-all}; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; CLI=$R/scripts/biel_field_jf/biel_field_jf.py
EP=${EP:-2}; EPD=${EPD:-1}; ROWS=${ROWS:-4096}; LOG=$OUT/logs/bounded_${CARDN}.log; mkdir -p $OUT/logs; cd $R
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONWARNINGS=ignore
step(){ local kind=$1 label=$2; shift 2; local t0=$(date +%s.%N) rc
  if [ $kind = gpu ] && [ $CARDN != cpu ]; then bash scripts/biel_field_jf/_bounded_gpu_jf.sh $CARDN "$label" "$@" --out $OUT >> $LOG 2>&1; rc=$?
  else CUDA_VISIBLE_DEVICES= $PY -u $CLI "$@" --out $OUT --device cpu >> $LOG 2>&1; rc=$?; fi
  printf '== %s %s %s rc=%d\n   wall %.1f s\n' "$(date '+%H:%M:%S')" "$kind" "$*" $rc "$(echo "$(date +%s.%N) - $t0" | bc)" >> $LOG
  [ $rc = 0 ] || { echo "STOP: $* rc=$rc" >> $LOG; exit $rc; }; }
protocol(){ local p=$1 ep=$2; shift 2; local arms="$*"
  step cpu pairs pairs --protocol $p
  step gpu "lambda $p" lambda --protocol $p
  step gpu "pretrain $p" pretrain --protocol $p --epochs $ep
  for r in 0.1 0.3 1 3; do step gpu "fit $p B_rho$r" fit --protocol $p --arm B_rho$r --epochs $ep; done
  step cpu select select --protocol $p
  for a in $arms; do step gpu "fit $p $a" fit --protocol $p --arm $a --epochs $ep; done; }
echo "== start $(date -Iseconds) out $OUT card $CARDN what $WHAT epochs $EP / $EPD rows $ROWS" >> $LOG
if [ $WHAT = smoke ]; then
  step cpu pairs pairs --protocol campaign_fold:3
  step gpu "lambda campaign_fold:3" lambda --protocol campaign_fold:3
  step gpu "pretrain campaign_fold:3" pretrain --protocol campaign_fold:3 --epochs $EP
  step gpu "fit campaign_fold:3 B_rho1" fit --protocol campaign_fold:3 --arm B_rho1 --epochs $EP
fi
if [ $WHAT = fold3 ] || [ $WHAT = all ]; then
  protocol campaign_fold:3 $EP C_b C_f C
  step cpu evaluate evaluate --protocol campaign_fold:3 --rows $ROWS
fi
if [ $WHAT = descriptive ] || [ $WHAT = all ]; then
  protocol descriptive_campaign $EPD C C_free C_weak
  step gpu "export descriptive" export --protocol descriptive_campaign --export-name descriptive_campaign__C
  step cpu examples examples --export-name descriptive_campaign__C
fi
echo "== done $(date -Iseconds)" >> $LOG
