#!/usr/bin/bash
# One-shot deployment of the Euler CPU preprocessing (plan §1 revised 2026-09-04; user: "delegate work to
# Euler asap"). Needs working `ssh euler` (publickey). Idempotent: re-running re-syncs and re-submits only
# what is not already queued/running. Jobs submitted (none depends on the max-extent verdict):
#   sidecars_array.sbatch  (per-tile provenance/density, network-bound, ~2 h)
#   rasters_array.sbatch   WITHHELD (3.5 TB as built; see DEPLOY_PLAN.md) — SUBMIT_RASTERS=1 after redesign
#   identity_fetch.sbatch  (two-tile identity inputs: Montreux + Rorschach)
# Products land under /cluster/scratch/$USER/spatial and out/ on Euler; rsync back with pull_from_euler.sh.
set -euo pipefail
HOST=${EULER_HOST:-euler.ethz.ch}
R=/home/jubooz/landscape_signatures
REMOTE=landscape_signatures                      # under $HOME on Euler (45 GB quota; code + small parquet only)
say() { echo "[deploy $(date '+%m-%d %H:%M:%S')] $*"; }

say "1/4 sync the package (code + region/tile tables + registry; no rasters, no LiDAR, no GLO-30)"
ssh "$HOST" "mkdir -p $REMOTE/v2/spatial/euler/out $REMOTE/v2/spatial/pilot $REMOTE/tools /cluster/scratch/\$USER/spatial/logs"
rsync -az --info=stats1 \
  --include='*.py' --include='*.sbatch' --include='*.md' --include='out/' --include='out/regions.parquet' --include='out/tiles.parquet' --exclude='out/*' --exclude='__pycache__' \
  "$R/v2/spatial/euler/" "$HOST:$REMOTE/v2/spatial/euler/"
rsync -az "$R/v2/spatial/scene_cloud.py" "$R/v2/spatial/sources_registry.json" "$HOST:$REMOTE/v2/spatial/"
rsync -az "$R/v2/spatial/pilot/fetch_pilot_data.py" "$R/v2/spatial/pilot/prep_rasters.py" "$HOST:$REMOTE/v2/spatial/pilot/"
rsync -az "$R/tools/spatial_cpu.yml" "$HOST:$REMOTE/tools/"

say "2/4 CPU env (conda-forge; created once, reused)"
ssh "$HOST" bash -s <<'REMOTE_ENV'
set -e
if [ ! -d "$HOME/envs/spatial_cpu" ]; then
  if command -v mamba >/dev/null 2>&1; then CM=mamba; elif command -v conda >/dev/null 2>&1; then CM=conda; else
    module load stack/2024-06 python/3.11 2>/dev/null || true
    if ! command -v conda >/dev/null 2>&1; then
      curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o /tmp/miniforge.sh
      bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"; source "$HOME/miniforge3/etc/profile.d/conda.sh"
    fi; CM=conda
  fi
  $CM env create -q -f "$HOME/landscape_signatures/tools/spatial_cpu.yml" -p "$HOME/envs/spatial_cpu"
fi
# the sbatch files source $HOME/miniconda3/etc/profile.d/conda.sh — point it at whatever conda exists
if [ ! -e "$HOME/miniconda3" ]; then
  for c in "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/anaconda3" "$(dirname "$(dirname "$(command -v conda 2>/dev/null || echo /x/x)")")"; do
    [ -f "$c/etc/profile.d/conda.sh" ] && ln -s "$c" "$HOME/miniconda3" && break
  done
fi
echo "env ready: $HOME/envs/spatial_cpu"
REMOTE_ENV

say "3/4 submit (skips a job that is already queued/running under the same name)"
ssh "$HOST" bash -s <<'REMOTE_SUBMIT'
set -e
cd "$HOME/landscape_signatures/v2/spatial/euler"
submit() { local name=$1 file=$2; if squeue -u "$USER" -h -n "$name" | grep -q .; then echo "$name already in queue — skipped"; else sbatch "$file"; fi; }
submit sp_sidecars sidecars_array.sbatch
submit sp_identity identity_fetch.sbatch
# sp_rasters is NOT submitted by default: as built (3 km / 17 km buffers, float32) it writes ~3.5 TB of
# overlapping mosaics (> 2.5 TB scratch, > the 2 TB drive) — redesign to non-overlapping products first
# (DEPLOY_PLAN.md §4). Set SUBMIT_RASTERS=1 only after that.
if [ "${SUBMIT_RASTERS:-0}" = "1" ]; then submit sp_rasters rasters_array.sbatch; else echo "sp_rasters withheld (see DEPLOY_PLAN.md §4)"; fi
squeue -u "$USER" -o "%.10i %.12j %.8T %.10M %.6D %R" | head -20
REMOTE_SUBMIT

say "4/4 done — monitor with: ssh $HOST squeue -u \$USER ; logs in /cluster/scratch/\$USER/spatial/logs"
