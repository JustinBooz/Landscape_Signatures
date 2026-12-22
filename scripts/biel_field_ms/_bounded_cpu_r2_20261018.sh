#!/usr/bin/env bash
# Bounded CPU engineering run r2 (after the neighbour field and the estimator repairs): corrected ladder, neighbour fits (2 epochs; and the
# reassigned control, 1 epoch), real-row exact resume of the neighbour field, re-evaluation of capture fold 0 on 1,500 rows, the region-fold
# stress path (atoms + neighbour 1 epoch + evaluation on 1,500 rows), export with the neighbour field, examples. Same production commands.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018/bounded; REC=$B/recipe_bounded.json; LOG=$B/logs/bounded_cpu_r2.log
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=
cd $R
say(){ echo "[bounded-r2 $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
run(){ say "start: $*"; local t0=$(date +%s); "$@" >> $LOG 2>&1; local rc=$?; say "rc=$rc ($(( $(date +%s) - t0 )) s): $*"; return $rc; }
S="$PY -u scripts/biel_field_ms/biel_field_ms.py"; O="--recipe $REC --out $B --device cpu"
run $S ladder $O || exit 1
run $S fit $O --protocol capture_fold:0 --variant neighbour --epochs 2 || exit 1
mkdir -p $B/resume_check_neighbour && cp -r $B/runs/capture_fold_0/fits/neighbour $B/resume_check_neighbour/uninterrupted && rm -rf $B/runs/capture_fold_0/fits/neighbour
run $S fit $O --protocol capture_fold:0 --variant neighbour --epochs 2 --stop-after-batches 200 || exit 1
run $S fit $O --protocol capture_fold:0 --variant neighbour --epochs 2 || exit 1
$PY - >> $LOG 2>&1 <<'PYEOF'
import torch, json
B = '/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018/bounded'
a = torch.load(B + '/resume_check_neighbour/uninterrupted/field_model.pt', weights_only=False)['model']; b = torch.load(B + '/runs/capture_fold_0/fits/neighbour/field_model.pt', weights_only=False)['model']
same = all(torch.equal(a[k], b[k]) for k in a); json.dump(dict(exact_resume_bitwise=same, tensors=len(a), interrupted_after_batches=200), open(B + '/resume_check_neighbour/result.json', 'w')); print('EXACT RESUME neighbour field (real rows, CPU):', same)
PYEOF
run $S fit $O --protocol capture_fold:0 --variant neighbour_reassigned --epochs 1 || exit 1
run $S evaluate $O --protocol capture_fold:0 --rows 1500 || exit 1
run $S atoms $O --protocol region_fold:3 || exit 1
for v in neighbour multires blind; do run $S fit $O --protocol region_fold:3 --variant $v --epochs 1 || exit 1; done
run $S evaluate $O --protocol region_fold:3 --rows 1500 || exit 1
run $S export $O --protocol capture_fold:0 --variant multires --export-name bounded_capture_fold_0__multires_r2 || exit 1
run $S examples $O --export-name bounded_capture_fold_0__multires_r2 || exit 1
say "BOUNDED CPU R2 DONE"
