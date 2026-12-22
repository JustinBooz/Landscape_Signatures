#!/usr/bin/env bash
# Lane A: one-pass exact atom Gram (both fold pairs) -> finalize -> exact spectrum -> token scores -> pole photos.
# Fold pair (1,3) runs on the 4090; (0,2) runs on the 5090 only if >= 22 GiB are free there, else on the 4090 after (1,3).
set -euo pipefail
cd /home/jubooz/landscape_signatures
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 SETTLE_S=45
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec >> v2_data/logs/sparse_atom_gram_full.log 2>&1
trap 'echo "FAILED line $LINENO at $(date -Is)"' ERR
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
G=graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925
[[ -s $G/pilot/pilot.json ]] || { echo 'pilot missing'; exit 1; }
free0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' ')
run_worker() {  # gpu
  CUDA_VISIBLE_DEVICES=$1 bash scripts/one_off/_gated_run.sh 30 sparse-atom-gram-gpu$1 "$PY" \
    scripts/one_off/sparse_atom_full_gram.py worker --gpu $1
}
if [[ ! -s $G/worker_gpu1_complete.json || ! -s $G/worker_gpu0_complete.json ]]; then
  if [[ "$free0" -ge 22000 && ! -s $G/worker_gpu0_complete.json ]]; then
    echo "GPU0 has ${free0} MiB free: running fold pairs in parallel $(date -Is)"
    ( run_worker 0 ) & p0=$!
    [[ -s $G/worker_gpu1_complete.json ]] || run_worker 1
    wait $p0
  else
    echo "GPU0 has ${free0} MiB free: running both fold pairs on the 4090 sequentially $(date -Is)"
    [[ -s $G/worker_gpu1_complete.json ]] || run_worker 1
    # the second pair also runs on card 1: same code path, folds chosen by --gpu 0's table but device 1
    [[ -s $G/worker_gpu0_complete.json ]] || CUDA_VISIBLE_DEVICES=1 bash scripts/one_off/_gated_run.sh 30 sparse-atom-gram-gpu0-on-card1 "$PY" \
      scripts/one_off/sparse_atom_full_gram.py worker --gpu 0 --card 1
  fi
fi
bash scripts/one_off/_gated_run.sh 65 sparse-atom-gram-finalize "$PY" scripts/one_off/sparse_atom_full_gram.py finalize
echo "gram finalize done $(date -Is)"
OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24 CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 50 sparse-atom-exact-spectrum "$PY" \
  scripts/one_off/sparse_atom_exact_spectrum.py run
echo "exact spectrum done $(date -Is)"
FIT=$G/full_exact/rayleigh.npz
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 10 sparse-atom-token-scores-prepare "$PY" scripts/one_off/sparse_atom_token_scores.py prepare --fit "$FIT"
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 40 sparse-atom-token-scores /usr/bin/bash scripts/one_off/_execute_sparse_atom_token_score_workers.sh
echo "token scores done $(date -Is)"
CUDA_VISIBLE_DEVICES="" bash scripts/one_off/_gated_run.sh 20 sparse-atom-axis-photo-review "$PY" \
  scripts/one_off/render_sparse_atom_axis_poles.py --candidates graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925/pole_candidates_full_exact.json
echo "Lane A complete $(date -Is)"
