#!/usr/bin/env bash
# The consumers of the DINO.txt atom pass, re-run once that pass finally succeeds on the converged dictionary.
# Found 2026-09-20 12:20 while auditing order: the atom pass had never run since convergence (it pointed at a codes
# file deleted on 09-16 and its cached reference carried an 11,571-term vocabulary), yet three instruments that read
# it had already run and reported success on its 2026-09-07 output.
#   [1] s39e regional-atom annex      — ran 09-20 07:52 against the 09-07 pass; the queue that ran it did not stop
#                                        when the pass it depends on had failed, because that queue was non-fatal.
#   [2] s43 zone-concept profiles     — last written 09-12, pre-convergence.
#   [3] s52 STL discovery             — last written 09-12, pre-convergence.
# Each waits on the pass actually succeeding; if it does not, nothing downstream runs and that is said plainly.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; LOG=$REPO/v2_data/logs/conv_fixups.log
AP=$REPO/graph_pipeline/outputs_v2_7b/interrogation/dinotxt_atom_pass/atom_summary.parquet
say(){ echo "[post-s42 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
w=0
while systemctl --user is-active --quiet s42-conv; do
  [ $((w % 1800)) -eq 0 ] && echo "[post-s42 $(date '+%m-%d %H:%M:%S')]   waiting for the atom pass (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
if [ ! -s "$AP" ] || [ "$(date -r "$AP" +%s)" -lt "$(date -d '2026-09-20 12:00' +%s)" ]; then
  say "ABORT: the atom pass did not produce a fresh atom_summary.parquet (still $(date -r "$AP" '+%m-%d %H:%M' 2>/dev/null || echo missing)) — NOTHING downstream is re-run"
  exit 1
fi
say "atom pass is fresh ($(date -r "$AP" '+%m-%d %H:%M')); re-running its consumers"
say "=== [1] regional-atom annex ==="
gate 30 s39e-post42 env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s39e_regional_atom_annex.py >>"$LOG" 2>&1 \
  && say "annex rc=0" || say "WARNING: annex rc!=0"
say "=== [2] zone-concept profiles ==="
gate 40 s43-post42 env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s43_zone_concept_profiles.py run >>"$LOG" 2>&1 \
  && say "zone concepts rc=0" || say "WARNING: zone concepts rc!=0"
say "=== [3] STL discovery ==="
gate 40 s52-post42 env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s52_stl_discovery.py run >>"$LOG" 2>&1 \
  && say "STL discovery rc=0" || say "WARNING: STL discovery rc!=0"
say "=== POST-ATOM-PASS DEPENDENTS DONE ==="
