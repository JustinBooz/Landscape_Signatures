#!/usr/bin/env bash
# _run_axes_variant_20260924.sh <variant> <outroot-dir>: the registered DINO explanatory-axes instrument on one ViT-L-family view
# (native CLS `vitl_v2`, or an isolated-signal control), for the axis comparison of v2/isolated_signal_recomputation_prereg.md §Downstream 3.
# Same stage list as the primary arm's chain; CPU only through the instrument's own memory-gated wrapper.
set -u
V=${1:?variant}; OUTROOT=${2:?outroot}
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
OUT=$OUTROOT/explanatory_axes_20260924
L=$REPO/v2_data/logs/axes_${V}.log
say(){ echo "[axes-$V $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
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
say "DONE — explanatory axes on $V"
