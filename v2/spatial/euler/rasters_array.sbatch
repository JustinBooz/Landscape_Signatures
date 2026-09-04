#!/usr/bin/bash
#SBATCH --job-name=sp_rasters
#SBATCH --array=0-581%6          # one task per region (out/regions.parquet, 582 regions), 6 concurrent
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G         # alti2 44x44 km at 2 m = 484M cells float32 ≈ 1.9 GB + tif decode
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/rasters_%A_%a.out
set -euo pipefail
ROOT=/cluster/scratch/$USER/spatial; mkdir -p "$ROOT/logs"
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate "$HOME/envs/spatial_cpu"
cd "$HOME/landscape_signatures/v2/spatial/euler"
REGION=$(python -c "import pandas as pd,sys; print(pd.read_parquet('out/regions.parquet').region_id.iloc[int(sys.argv[1])])" "$SLURM_ARRAY_TASK_ID")
python fetch_rasters_region.py --region "$REGION" --root "$ROOT" --workers 8
