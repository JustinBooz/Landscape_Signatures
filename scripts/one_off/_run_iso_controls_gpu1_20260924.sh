#!/usr/bin/env bash
# The two control arms' reduced geometry batteries on the 4090 (GPU 1), sequentially, while the primary arm runs on the 5090
# (v2/isolated_signal_recomputation_prereg.md; the main sequencer's later GPU-0 launches of the same units skip on their markers).
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
L=$REPO/v2_data/logs/iso_sequencer_20260924.log
say(){ echo "[iso-controls-gpu1 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
for arm in rec lo; do
  say "launch iso-geom-$arm (reduced, GPU 1)"
  systemd-run --user --unit=iso-geom-$arm -p ManagedOOMPreference=avoid --working-directory="$REPO" /usr/bin/bash -c "bash scripts/one_off/_gated_run.sh 50 iso-geom-$arm /usr/bin/bash scripts/one_off/_run_isolated_geometry_20260924.sh $arm reduced 1" >>"$L" 2>&1
  sleep 30; while systemctl --user is-active --quiet iso-geom-$arm; do sleep 120; done
  [ -f "$REPO/graph_pipeline/outputs_v2_vitl_$arm/ISOLATED_GEOMETRY_DONE.marker" ] && say "iso-geom-$arm DONE" || say "WARNING: iso-geom-$arm ended without its marker (resumable)"
done
say "controls on GPU 1 finished"
