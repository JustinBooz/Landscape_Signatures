#!/usr/bin/env bash
# Submit after destination certification; no jobs are submitted by preparation.
# The scheduler's partition/account are supplied at sbatch invocation.
#SBATCH --job-name=biel-native33
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=biel-%A-%a.log
set -euo pipefail
: "${BIEL_BUNDLE:?absolute verified bundle path required}"
: "${BIEL_OUTPUT:?persistent run directory required}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$BIEL_OUTPUT"
if [[ -n ${BIEL_SIF:-} ]]; then
  runner=(apptainer exec --nv --bind "$BIEL_BUNDLE:$BIEL_BUNDLE:ro" \
    --bind "$BIEL_OUTPUT:$BIEL_OUTPUT:rw" "$BIEL_SIF" \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python)
else
  : "${BIEL_PYTHON:?Python in certified conda runtime, or BIEL_SIF, required}"
  runner=("$BIEL_PYTHON")
fi
task=${SLURM_ARRAY_TASK_ID:-0}
seed=$((20260930 + task))
config=${BIEL_CONFIG:-baseline64.json}
mode=${BIEL_MODE:-full}
out="$BIEL_OUTPUT/${config%.json}/${mode}/seed-${seed}"
# Forward the scheduler's pre-timeout notice to the trainer. Its exit 75 means
# checkpointed, NOT complete. Resubmit the same job to resume (no unbounded requeue).
child=''
forward() { [[ -z "$child" ]] || kill -USR1 "$child" 2>/dev/null || true; }
trap forward USR1 TERM INT
"${runner[@]}" "$BIEL_BUNDLE/tools/train_cloud.py" --bundle "$BIEL_BUNDLE" \
  --out "$out" --config "$config" --seed "$seed" --mode "$mode" &
child=$!
set +e
wait "$child"
rc=$?
if kill -0 "$child" 2>/dev/null; then wait "$child"; rc=$?; fi
exit "$rc"
