#!/usr/bin/bash
#SBATCH --job-name=sp_identity
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --time=03:00:00
#SBATCH --output=/cluster/scratch/%u/spatial/logs/identity_%j.out
# Two-tile identity check, Euler side: fetch + prepare Montreux 2559-1142 and Rorschach (gen-2) with the
# SAME pilot code path (fetch_pilot_data.py -> prep_rasters.py), then rsync the roots home and run
# identity_check.py locally against the pilot data (side A). Tiles: pass as $TILES (default both).
set -euo pipefail
# Euler compute nodes have no direct internet: route HTTP(S) through the ETH proxy (module eth_proxy sets
# http_proxy/https_proxy; urllib + requests honour them). Verified 2026-09-04 after every task of round 1 failed
# with 'Cannot assign requested address'.
{ source /etc/profile.d/lmod.sh 2>/dev/null || source /cluster/apps/local/env2lmod.sh 2>/dev/null || true; } ; module load eth_proxy 2>/dev/null || true
export http_proxy=${http_proxy:-http://proxy.service.consul:3128} https_proxy=${https_proxy:-http://proxy.service.consul:3128}
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
ROOT=/cluster/scratch/$USER/spatial/identity; mkdir -p "$ROOT" "$(dirname "$ROOT")/logs"
export PDAL_DRIVER_PATH="${PDAL_DRIVER_PATH:-}"; set +u; source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || true; conda activate "$HOME/envs/spatial_cpu"; set -u   # conda activate.d scripts reference unset vars (PDAL) — never run them under set -u (Euler failure 2026-09-04)
cd "$HOME/landscape_signatures/v2/spatial/pilot"
# The pilot scripts write relative to the checkout (pilot/data[/<tile>], pilot/out/rasters[_<tile>]);
# on Euler the checkout lives in $HOME (quota 45 GB; the two tiles need ~10 GB). Afterwards:
#   rsync -aP euler:~/landscape_signatures/v2/spatial/pilot/{data,out} <local>/euler_identity/pilot/
# and run identity_check.py with --root-a v2/spatial/pilot --root-b <local>/euler_identity/pilot.
for T in ${TILES:-2559-1142 2757-1260}; do
  python fetch_pilot_data.py --tile "$T" && python prep_rasters.py --tile "$T" --no-glo
done
echo "identity inputs ready in the checkout — rsync pilot/{data,out} home and run identity_check.py"
