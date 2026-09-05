#!/usr/bin/bash
#SBATCH --job-name=sp_ag_big
#SBATCH --array=0-42%1          # the 43 large municipalities (> 9.2 GB), largest first, throttled to 3.8 MB/s (AGIS per-client quota ~9.5 GB/20 min); runs AFTER the small-set array (dependency) so the two never share the quota
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G         # laspy full read of one LAS at a time
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/agbig_%A_%a.out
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
export AG_MAX_BYTES=0 AG_MAX_RATE=3000000 AG_RETRY_DEFERRED=1 AG_RETRY_SLEEP_LARGE=900
python fetch_ag.py --list out/ag_local_list.txt --reverse --index "$SLURM_ARRAY_TASK_ID" --nindex 43 --root "$ROOT"
