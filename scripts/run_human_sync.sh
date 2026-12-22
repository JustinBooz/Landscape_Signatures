#!/usr/bin/env bash
set -euo pipefail
task_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
task_runtime=/media/jubooz/Data_2/human_study_sync_20261103/runtime
export PYTHONPATH="$task_repo:$task_runtime${PYTHONPATH:+:$PYTHONPATH}"
cd "$task_repo"
exec /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m tools.human_sync "$@"
