#!/usr/bin/env bash
# Bounded GPU timing for the multiscale field's local budget, on ONE card while campaign 2 leaves it idle. Takes the campaign's own card
# lock non-blocking (refuses if held), refuses if any compute process is on the card, hard timeout. Reuses the bounded CPU run's atoms of
# capture fold 0 (same recipe, same binding) in its own output folder. Measures: atom selection + distances, fit epochs, evaluation rows/s.
set -u
CARD=${1:?card uuid}; R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; B=$R/v2_data/biel_field_multiscale_20261018/bounded; G=$R/v2_data/biel_field_multiscale_20261018/bounded_gpu
REC=$B/recipe_bounded.json; LOG=$G/logs/gpu_timing.log; mkdir -p $G/logs $G/runs/capture_fold_0
say(){ echo "[gpu-timing $(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
exec 8>"$R/v2_data/.biel_field_gpu_${CARD}.lock"; flock -n 8 || { say "card lock held by another worker: refused"; exit 2; }
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$CARD"; then say "card busy: refused"; exit 2; fi
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd $R; [ -d $G/runs/capture_fold_0/atoms ] || cp -r $B/runs/capture_fold_0/atoms $G/runs/capture_fold_0/atoms; cp -n $B/runs/capture_fold_0/protocol.json $G/runs/capture_fold_0/ 2>/dev/null
run(){ say "start: $*"; local t0=$(date +%s); timeout 2400 "$@" >> $LOG 2>&1; local rc=$?; say "rc=$rc ($(( $(date +%s) - t0 )) s): $*"; return $rc; }
S="$PY -u scripts/biel_field_ms/biel_field_ms.py"; O="--recipe $REC --out $G --device cuda"
$PY - >> $LOG 2>&1 <<'PYEOF'
import sys, time, numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms import prototypes as PR
g = np.random.default_rng(0); Y = g.normal(size=(128631, 4096)).astype(np.float16); w = np.ones(len(Y))
for M in (256, 1024):
    torch.cuda.synchronize(); t = time.time(); PR.kmeanspp(Y, w, M, 0, 'cuda', log=lambda *_: None); torch.cuda.synchronize(); print(f'GPU kmeans++ M={M}: {time.time() - t:.1f} s', flush=True)
A = Y[:4096].astype(np.float32); t = time.time(); PR.distances(Y, A, 'cuda'); torch.cuda.synchronize(); print(f'GPU distances 128,631 x 4,096 atoms x 4,096 dims: {time.time() - t:.1f} s', flush=True)
PYEOF
run $S fit $O --protocol capture_fold:0 --variant multires --epochs 3
run $S fit $O --protocol capture_fold:0 --variant blind --epochs 2
run $S fit $O --protocol capture_fold:0 --variant neighbour --epochs 3
run $S evaluate $O --protocol capture_fold:0 --rows 8000
say "GPU TIMING DONE"; flock -u 8
