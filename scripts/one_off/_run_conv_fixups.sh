#!/usr/bin/env bash
# Repairs for the three items of `conv-queue-cpu` that failed on 2026-09-20 between 07:09 and 07:22 and were not
# noticed until 11:52, because that queue was written non-fatal and had no log watch on it (watch now armed).
#   [1] s42 DINO.txt atom pass — refused with "atom-pass battery marker missing/stale"; the battery is run first here.
#       Reads the 7B codes on the root NVMe, so it does not contend with the image extraction.
#   [2] the ViT-L regional arm — `s39b_region_codes_pool.py` died with SIGSEGV two minutes in, AFTER the arm's own
#       wipe rule had already cleared `outputs_v2_vitl/regional_atoms/` (its 2026-09-11 e40 contents, which were
#       slated for replacement anyway). The pool reads the region codes from EXTERNAL_3, which the 526,306-frame
#       image extraction is writing to at the same time, so this waits for that extraction to finish before retrying.
#   [3] s39h naming join — cascaded from [2]; runs once the arm is back.
# Each step logs its own result. Non-fatal between steps, but every result is on the watched log.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/conv_fixups.log
STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
VITL=$REPO/graph_pipeline/outputs_v2_vitl/regional_atoms
say(){ echo "[fixups $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
# [1] s42: battery first, then the pass
say "=== [1] s42 atom-pass battery ==="
gate 30 s42-battery env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s42_dinotxt_atom_pass.py battery >>"$LOG" 2>&1 \
  && say "s42 battery rc=0" || say "WARNING: s42 battery rc!=0 — the pass is skipped"
if /usr/bin/grep -q "s42 battery rc=0" "$LOG"; then
  say "=== [1b] s42 DINO.txt atom pass (converged scene codes) ==="
  gate 40 s42-conv-retry env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= nice -n 10 \
    $PY graph_pipeline/s42_dinotxt_atom_pass.py run >>"$LOG" 2>&1 && say "s42 rc=0" || say "WARNING: s42 rc!=0"
fi
# [2] the ViT-L arm, once EXTERNAL_3 is no longer being written by the extraction
w=0
until [ -s "$STORE/extract_report.json" ] && [ "$STORE/extract_report.json" -nt "$STORE/conv_selection.marker" ]; do
  [ $((w % 1800)) -eq 0 ] && echo "[fixups $(date '+%m-%d %H:%M:%S')]   waiting for the image extraction to release EXTERNAL_3 (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
say "extraction finished: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print({k:d.get(k) for k in ("sampled","on_disk","missing")})' "$STORE/extract_report.json" 2>/dev/null)"
say "=== [2] ViT-L regional arm on the converged config (retry) ==="
gate 40 s39-vitl-conv-retry env S39_CONFIG=lattice8_vitl_m32768_k64_s0_conv S39_OUT=$VITL \
  /usr/bin/bash scripts/one_off/_run_s39_vitl_e20.sh >>"$LOG" 2>&1 && say "ViT-L arm rc=0" || say "WARNING: ViT-L arm rc!=0"
if [ -s "$VITL/membership.parquet" ]; then
  say "=== [3] s39h naming join ==="
  gate 30 s39h-conv-retry env S36_TAG=conv CUDA_VISIBLE_DEVICES= nice -n 10 \
    $PY graph_pipeline/s39h_vitl_naming.py >>"$LOG" 2>&1 && say "s39h rc=0" || say "WARNING: s39h rc!=0"
else
  say "WARNING: the ViT-L arm left no membership.parquet — s39h skipped"
fi
say "=== FIXUPS DONE ==="
