#!/usr/bin/env bash
# All heavy axis stages enter the common memory gate; no GPU/job manipulation.
set -euo pipefail
REPO=/home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export LANDSCAPE_VARIANT=7b_v2 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO/graph_pipeline"
stage=${1:?stage required: battery, prepare, benchmark, stats, fit, snapshot, semantic, scales, peer}
shift
case "$stage" in
 battery) need=8;;
 prepare|snapshot|peer) need=20;;
 benchmark|stats|fit|semantic|scales) need=12;;
 *) echo 'unsupported heavy stage' >&2; exit 2;;
esac
exec bash "$REPO/scripts/one_off/_gated_run.sh" "$need" "dino-axes-$stage" \
 nice -n 5 "$PY" -m explanatory_axes.cli "$stage" "$@"
