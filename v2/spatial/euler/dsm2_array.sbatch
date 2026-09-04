#!/usr/bin/bash
#SBATCH --job-name=sp_dsm2
#SBATCH --array=0-596%6          # one task per 10 km region (out/dsm2_regions.txt, 597 entries incl. neighbourhood-only regions)
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1G         # region block 2 x 50 MB uint16 + tif decode; cache of 0.5 m tiles bounded by --workers
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/dsm2_%A_%a.out
set -euo pipefail
ROOT=/cluster/scratch/$USER/spatial; mkdir -p "$ROOT/logs"
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate "$HOME/envs/spatial_cpu"
cd "$HOME/landscape_signatures/v2/spatial/euler"
REGION=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" out/dsm2_regions.txt)
python build_dsm2_region.py --region "$REGION" --root "$ROOT/dsm2_blocks" --workers 8
