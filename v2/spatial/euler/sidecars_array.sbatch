#!/usr/bin/bash
#SBATCH --job-name=sp_sidecars
#SBATCH --array=0-199%12         # 200 chunks of ~254 tiles; network-bound (STAC + HEAD + 4 KiB range reads)
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/sidecars_%A_%a.out
set -euo pipefail
# Euler compute nodes have no direct internet: route HTTP(S) through the ETH proxy (module eth_proxy sets
# http_proxy/https_proxy; urllib + requests honour them). Verified 2026-09-04 after every task of round 1 failed
# with 'Cannot assign requested address'.
{ source /etc/profile.d/lmod.sh 2>/dev/null || source /cluster/apps/local/env2lmod.sh 2>/dev/null || true; } ; module load eth_proxy 2>/dev/null || true
export http_proxy=${http_proxy:-http://proxy.service.consul:3128} https_proxy=${https_proxy:-http://proxy.service.consul:3128}
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
ROOT=/cluster/scratch/$USER/spatial; mkdir -p "$ROOT/logs"
export PDAL_DRIVER_PATH="${PDAL_DRIVER_PATH:-}"; set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate "$HOME/envs/spatial_cpu"; set -u   # conda activate.d scripts reference unset vars (PDAL) — never run them under set -u (Euler failure 2026-09-04)
cd "$HOME/landscape_signatures/v2/spatial/euler"
python sidecars.py --chunk "$SLURM_ARRAY_TASK_ID" --nchunks 200 --root "$ROOT"
