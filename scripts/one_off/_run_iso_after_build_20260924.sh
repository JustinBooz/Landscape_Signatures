#!/usr/bin/env bash
# Sequencer for the isolated-signal recomputation (user 2026-09-24 03:50): waits for the attested memmaps, then runs the full geometry
# battery on the primary arm (5090 = GPU 0) beside the native region discovery (4090), then the reduced battery on the two controls.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
ISO=$REPO/graph_pipeline/outputs_v2_vitl_iso
L=$REPO/v2_data/logs/iso_sequencer_20260924.log
say(){ echo "[iso-seq $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
launch(){ systemd-run --user --unit="$1" -p ManagedOOMPreference=avoid --working-directory="$REPO" /usr/bin/bash -c "$2" >>"$L" 2>&1; say "launched $1"; }
until [ -f "$ISO/V2_ALIGNMENT_ATTESTED.marker" ]; do
  systemctl --user is-active --quiet iso-recon || { sleep 30; [ -f "$ISO/V2_ALIGNMENT_ATTESTED.marker" ] || { say "ABORT: iso-recon ended without the alignment marker"; exit 2; }; }
  sleep 60; done
say "memmaps attested"
launch iso-geom-iso "bash scripts/one_off/_gated_run.sh 50 iso-geom-iso /usr/bin/bash scripts/one_off/_run_isolated_geometry_20260924.sh iso full 0"
sleep 90
launch iso-regions "bash scripts/one_off/_run_iso_regions_20260924.sh iso"
while systemctl --user is-active --quiet iso-geom-iso; do sleep 120; done
[ -f "$ISO/ISOLATED_GEOMETRY_DONE.marker" ] || say "WARNING: primary geometry ended without its marker (resumable: relaunch iso-geom-iso)"
launch iso-geom-rec "bash scripts/one_off/_gated_run.sh 50 iso-geom-rec /usr/bin/bash scripts/one_off/_run_isolated_geometry_20260924.sh rec reduced 0"
while systemctl --user is-active --quiet iso-geom-rec; do sleep 120; done
launch iso-geom-lo "bash scripts/one_off/_gated_run.sh 50 iso-geom-lo /usr/bin/bash scripts/one_off/_run_isolated_geometry_20260924.sh lo reduced 0"
while systemctl --user is-active --quiet iso-geom-lo; do sleep 120; done
say "sequencer DONE"
