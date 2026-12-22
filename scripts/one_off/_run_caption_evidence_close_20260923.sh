#!/usr/bin/env bash
# 2026-09-23 23:1x (pipeline session, taking over ChatGPT's lane at the user's word "Full speed ahead NOW"): the two caption
# steps ChatGPT built and certified but did not run before its usage limit — the all-atom caption-support table
# (audit_all_atom_caption_support.py, contract in caption_evidence/all_atom_caption_support/contract.json) and the production
# held-out-creator description transfer (atom_caption_transfer.py nominate → validate; its split and pilot are done).
# CPU only, through the memory gate; never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
L=$REPO/v2_data/logs/caption_evidence_close_20260923.log
say(){ echo "[caption-evidence-close $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
export SETTLE_S=10 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
say "=== [1] all-atom caption support ==="
bash scripts/one_off/_gated_run.sh 8 all-atom-caption-support nice -n 10 "$PY" scripts/one_off/audit_all_atom_caption_support.py >>"$L" 2>&1; say "support rc=$?"
for st in nominate validate; do
  say "=== [2] caption transfer $st (production) ==="
  bash scripts/one_off/_gated_run.sh 8 "atom-caption-transfer-$st" nice -n 10 "$PY" scripts/one_off/atom_caption_transfer.py "$st" >>"$L" 2>&1; rc=$?; say "$st rc=$rc"; [ $rc -ne 0 ] && { say "ABORT after $st"; exit 3; }
done
say "=== DONE ==="
