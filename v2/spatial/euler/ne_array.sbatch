#!/usr/bin/bash
#SBATCH --job-name=sp_ne
#SBATCH --array=0-16%4           # 17 NE regions (out/ne_regions.txt); ~364 GB total, network-bound
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/ne_%A_%a.out
set -euo pipefail
ROOT=/cluster/scratch/$USER/spatial; mkdir -p "$ROOT/logs"
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate "$HOME/envs/spatial_cpu"
cd "$HOME/landscape_signatures/v2/spatial/euler"
REGION=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" out/ne_regions.txt)
python fetch_ne.py --region "$REGION" --root "$ROOT" --workers 4
