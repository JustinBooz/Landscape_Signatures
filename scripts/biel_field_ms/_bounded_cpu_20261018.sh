#!/usr/bin/env bash
# Bounded CPU engineering run of the multiscale field on real rows (capture fold 0; plus the region-fold stress path and exact resume).
# Every stage is the production command with bounded options; outputs under v2_data/biel_field_multiscale_20261018/bounded/ (labelled bounded).
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018/bounded; REC=$B/recipe_bounded.json; LOG=$B/logs/bounded_cpu.log
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=
cd $R
say(){ echo "[bounded $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
run(){ say "start: $*"; local t0=$(date +%s); "$@" >> $LOG 2>&1; local rc=$?; say "rc=$rc ($(( $(date +%s) - t0 )) s): $*"; return $rc; }
S="$PY -u scripts/biel_field_ms/biel_field_ms.py"; O="--recipe $REC --out $B --device cpu"
run $S inputs $O || exit 1
run $S ladder $O || exit 1
run $S atoms $O --protocol capture_fold:0 || exit 1
# exact resume on real rows: (a) uninterrupted bounded fit of 1 epoch; (b) interrupted after 30 batches and resumed to the same end
run $S fit $O --protocol capture_fold:0 --variant multires --epochs 1 || exit 1
mkdir -p $B/resume_check && cp -r $B/runs/capture_fold_0/fits/multires $B/resume_check/uninterrupted && rm -rf $B/runs/capture_fold_0/fits/multires
run $S fit $O --protocol capture_fold:0 --variant multires --epochs 1 --stop-after-batches 30 || exit 1
run $S fit $O --protocol capture_fold:0 --variant multires --epochs 1 || exit 1
$PY - >> $LOG 2>&1 <<'PYEOF'
import torch, json
B = '/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018/bounded'
a = torch.load(B + '/resume_check/uninterrupted/field_model.pt', weights_only=False)['model']; b = torch.load(B + '/runs/capture_fold_0/fits/multires/field_model.pt', weights_only=False)['model']
same = all(torch.equal(a[k], b[k]) for k in a); json.dump(dict(exact_resume_bitwise=same, tensors=len(a)), open(B + '/resume_check/result.json', 'w')); print('EXACT RESUME (real rows, CPU):', same)
PYEOF
for v in blind fourier multires_obs multires_reassigned multires_zgeom_detached multires_zgeom_control; do run $S fit $O --protocol capture_fold:0 --variant $v --epochs 1 || exit 1; done
run $S evaluate $O --protocol capture_fold:0 --rows 1500 || exit 1
run $S export $O --protocol capture_fold:0 --variant multires --export-name bounded_capture_fold_0__multires || exit 1
run $S examples $O --export-name bounded_capture_fold_0__multires || exit 1
say "BOUNDED CPU DONE"
