#!/usr/bin/bash
# Bring finished Euler products home (resumable). Sidecars + identity inputs are small; regional rasters are
# ~1–2 GB per region (582 regions) — pull those to the 2 TB asset drive when it is mounted (EULER_PULL_DEST).
set -euo pipefail
HOST=${EULER_HOST:-euler.ethz.ch}
DEST=${EULER_PULL_DEST:-/home/jubooz/landscape_signatures/v2/spatial/euler/out}
rsync -aP --partial "$HOST:/cluster/scratch/\$USER/spatial/sidecars/" "$DEST/sidecars/"   # sbatch writes to scratch (--root $ROOT)
rsync -aP --partial "$HOST:landscape_signatures/v2/spatial/euler/out/identity/" "$DEST/identity/" 2>/dev/null || true
rsync -aP --partial "$HOST:/cluster/scratch/\$USER/spatial/rasters_region/" "$DEST/rasters_region/" 2>/dev/null || true
