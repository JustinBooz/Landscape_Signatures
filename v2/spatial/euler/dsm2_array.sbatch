#!/usr/bin/bash
#SBATCH --job-name=sp_dsm2
#SBATCH --array=0-596%6          # one task per 10 km region (out/dsm2_regions.txt, 597 entries incl. neighbourhood-only regions)
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1G         # region block 2 x 50 MB uint16 + tif decode; cache of 0.5 m tiles bounded by --workers
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/dsm2_%A_%a.out
set -euo pipefail
# Euler compute nodes have no direct internet: route HTTP(S) through the ETH proxy (module eth_proxy sets
# http_proxy/https_proxy; urllib + requests honour them). Verified 2026-09-04 after every task of round 1 failed
# with 'Cannot assign requested address'.
{ source /etc/profile.d/lmod.sh 2>/dev/null || source /cluster/apps/local/env2lmod.sh 2>/dev/null || true; } ; module load eth_proxy 2>/dev/null || true
export http_proxy=${http_proxy:-http://proxy.service.consul:3128} https_proxy=${https_proxy:-http://proxy.service.consul:3128}
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
ROOT=/cluster/scratch/$USER/spatial; mkdir -p "$ROOT/logs"
source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true
# PDAL's activate.d script references PDAL_DRIVER_PATH unset -> dies under set -u (round-2 failure 2026-09-04)
export PDAL_DRIVER_PATH="${PDAL_DRIVER_PATH:-}"; set +u; conda activate "$HOME/envs/spatial_cpu"; set -u
cd "$HOME/landscape_signatures/v2/spatial/euler"
REGION=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" out/dsm2_regions.txt)
python build_dsm2_region.py --region "$REGION" --root "$ROOT/dsm2_blocks" --workers 8
