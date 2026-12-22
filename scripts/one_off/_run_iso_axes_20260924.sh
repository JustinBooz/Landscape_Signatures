#!/usr/bin/env bash
# Explanatory axes on the capture-removed arm (v2/isolated_signal_recomputation_prereg.md §Downstream 3): the registered DINO instrument
# (dino_explanatory_axes_prereg.md; CLI re-certified 04:05 after accepting the arm variants) through its own memory-gated wrapper, CPU only.
# Waits for the arm's alignment marker. Stages: prepare → benchmark → stats → fit → snapshot → semantic → scales k64 → peer vitl_v2 k64.
set -u
ARM=${1:-iso}; V=vitl_${ARM}_v2
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
OUTROOT=$REPO/graph_pipeline/outputs_v2_vitl_$ARM; OUT=$OUTROOT/explanatory_axes_20260924
L=$REPO/v2_data/logs/iso_axes_${ARM}.log
say(){ echo "[iso-axes-$ARM $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
until [ -f "$OUTROOT/V2_ALIGNMENT_ATTESTED.marker" ]; do sleep 60; done
say "=== explanatory axes on $V -> $OUT ==="
run(){ say "stage $*"; CUDA_VISIBLE_DEVICES= bash scripts/one_off/_run_dino_explanatory_axes.sh "$@" >>"$L" 2>&1; local rc=$?; say "rc=$rc $1"; [ $rc -ne 0 ] && exit 3; return 0; }
run prepare --variant $V --out "$OUT"
run benchmark --variant $V --out "$OUT"
run stats --variant $V --out "$OUT"
run fit --variant $V --out "$OUT"
run snapshot --variant $V --out "$OUT"
run semantic --variant $V --out "$OUT"
run scales --variant $V --out "$OUT" --rank 64
run peer --variant $V --out "$OUT" --peer vitl_v2 --rank 64
say "DONE — explanatory axes on $V"
