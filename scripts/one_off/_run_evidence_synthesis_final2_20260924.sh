#!/usr/bin/env bash
# Final generation under amendment 1 (2026-09-24 00:02): comparison generation on the registered F rule (kept beside the final one),
# final synthesis on the amended rule, stage-2 corpus index (4 workers), illustrated tier sheet. CPU only, memory-gated. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$REPO/v2_data/logs/evidence_synthesis_20260923.log
S=$REPO/graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923
say(){ echo "[synthesis-final2 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 SETTLE_S=10
say "=== [0] comparison generation: registered F rule ==="
bash scripts/one_off/_gated_run.sh 12 evidence-synthesis-registered nice -n 10 "$PY" scripts/one_off/atom_landscape_evidence_synthesis.py synthesize --f-rule registered --out "$S/evidence_synthesis_registered_F_rule" >>"$L" 2>&1; say "registered-rule rc=$?"
say "=== [1] final synthesis (amended F rule; arms incl. T and F) ==="
bash scripts/one_off/_gated_run.sh 12 evidence-synthesis-final nice -n 10 "$PY" scripts/one_off/atom_landscape_evidence_synthesis.py synthesize >>"$L" 2>&1; rc=$?; say "synthesize rc=$rc"; [ $rc -ne 0 ] && exit 3
/usr/bin/grep -q '"generation": "final"' "$S/evidence_synthesis/summary.json" || { say "ABORT: not a final generation"; exit 4; }
say "=== [2] corpus prioritization index (stage 2, 4 workers) ==="
bash scripts/one_off/_gated_run.sh 16 evidence-index nice -n 10 "$PY" scripts/one_off/atom_landscape_evidence_synthesis.py index --workers 4 >>"$L" 2>&1; say "index rc=$?"
say "=== [3] illustrated tier sheet ==="
nice -n 10 "$PY" scripts/one_off/landscape_signal_tier_sheet.py --n 60 >>"$L" 2>&1; say "sheet rc=$?"
say "=== DONE ==="
