#!/usr/bin/env bash
# Final generation of the per-atom landscape-evidence synthesis and the corpus prioritization index (2026-09-23/24; user 23:11
# "Full speed ahead NOW"). Waits for the screen-fixedness receipt, then: synthesize (arms G,A,S,P,C,T,F) → index (stage 2, all
# 16,576,564 frames, 4 workers) → illustrated tier sheet. Each heavy stage through the memory gate; CPU only. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$REPO/v2_data/logs/evidence_synthesis_20260923.log
F=$REPO/graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/screen_fixedness/complete.json
say(){ echo "[synthesis-final $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 SETTLE_S=10
w=0; until [ -s "$F" ] || ! systemctl --user is-active --quiet screen-fixedness; do sleep 30; w=$((w+30)); [ $((w % 600)) -eq 0 ] && say "waiting for the screen-fixedness receipt (${w}s)"; done
[ -s "$F" ] || { say "ABORT: screen-fixedness ended without a receipt"; exit 2; }
say "=== [1] final synthesis (arms incl. T and F) ==="
bash scripts/one_off/_gated_run.sh 12 evidence-synthesis-final nice -n 10 "$PY" scripts/one_off/atom_landscape_evidence_synthesis.py synthesize >>"$L" 2>&1; rc=$?; say "synthesize rc=$rc"; [ $rc -ne 0 ] && exit 3
/usr/bin/grep -q '"generation": "final"' graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/evidence_synthesis/summary.json || { say "ABORT: not a final generation"; exit 4; }
say "=== [2] corpus prioritization index (stage 2, 4 workers) ==="
bash scripts/one_off/_gated_run.sh 16 evidence-index nice -n 10 "$PY" scripts/one_off/atom_landscape_evidence_synthesis.py index --workers 4 >>"$L" 2>&1; rc=$?; say "index rc=$rc"
say "=== [3] illustrated tier sheet ==="
nice -n 10 "$PY" scripts/one_off/landscape_signal_tier_sheet.py --n 60 >>"$L" 2>&1; say "sheet rc=$?"
say "=== DONE ==="
