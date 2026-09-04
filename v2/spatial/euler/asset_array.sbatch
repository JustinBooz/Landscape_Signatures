#!/usr/bin/bash
#SBATCH --job-name=scene_asset
#SBATCH --array=0-109%6          # ~110 geographic batches (20 x 20 km), 6 concurrent within the 48-core share
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G         # 24 GiB per task; 6 tasks = 144 GiB requested, scheduler caps at the share
#SBATCH --time=24:00:00          # public-share maximum; every task is idempotent (finished tiles are skipped)
#SBATCH --output=/cluster/scratch/%u/scene_asset/logs/%A_%a.out
# National scene asset for the spatial leg (v2/spatial/EULER_PLAN.md). One task = one batch of 1-km tiles:
# STAC query -> resumable download -> per-tile: decompress, drop classes 7/18, LoD thinning per design §2.2,
# COPC write, sha + provenance row -> delete raw tile. Re-submit the same array after a wall-clock kill.
set -euo pipefail
export OMP_NUM_THREADS=1
ROOT=/cluster/scratch/$USER/scene_asset
mkdir -p "$ROOT/logs" "$ROOT/copc" "$ROOT/raw"
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate "$HOME/envs/spatial_cpu"
cd "$HOME/landscape_signatures/v2/spatial/euler"
python build_scene_asset.py batch \
  --batch-index "$SLURM_ARRAY_TASK_ID" --batch-km 20 \
  --root "$ROOT" --workers 4 --params "$ROOT/thinning_params.json"
