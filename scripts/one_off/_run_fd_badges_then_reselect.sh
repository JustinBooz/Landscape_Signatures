#!/usr/bin/env bash
# Repair of an ordering error in `_run_scene_atoms_rebuild_conv.sh` (2026-09-20 06:12): that script wipes
# `regional_atoms_fd/` before rebuilding it, which removes `zone_specific_capture_check.parquet`, and the caption
# selector requires that file. The badge run had been queued AFTER the selection instead of before it, so the
# re-selection aborted with FileNotFoundError. Correct order, run here:
#   [1] s40_fd_capture_check  — capture-sequence badges on the rebuilt lineage atoms
#   [2] the caption re-selection on the rebuilt atoms
#   [3] relaunch the scene backfill, which then captions only the delta
# Nothing else about the rebuild is redone; the zone atoms and the lineage arm are already on the converged fit.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/scene_atoms_rebuild_conv.log
STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
RAFD=$REPO/graph_pipeline/outputs_v2_7b/regional_atoms_fd
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LANDSCAPE_VARIANT=7b_v2
say(){ echo "[fd-badges $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ say "ABORT: $1"; exit 1; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
say "=== [1] capture-sequence badges on the rebuilt lineage atoms ==="
gate 40 s40-capture-check-fd env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s40_fd_capture_check.py >>"$LOG" 2>&1 \
  || die "capture check"
[ -f "$RAFD/zone_specific_capture_check.parquet" ] || die "capture check wrote nothing"
say "badges written: $(date -r $RAFD/zone_specific_capture_check.parquet '+%m-%d %H:%M')"
say "=== [2] caption re-selection on the rebuilt atoms ==="
gate 30 s40sel-rebuild2 env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s40_targeted_caption_select.py \
  --top 300 --store "$STORE" --layer fd_region --atoms-dir "$RAFD" --campaign fd_atoms >>"$LOG" 2>&1 || die "re-selection"
$PY - >>"$LOG" 2>&1 <<'PY'
import pandas as pd, json, os
S="/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/fd_atoms"
new=pd.read_parquet(f"{S}/frames.parquet"); old=pd.read_parquet(f"{S}/frames_staleatoms_2026-09-19.parquet")
done={}
for m in ("molmo2","gemma4"):
    p=f"{S}/captions/arm-empty_{m}.jsonl"
    done[m]={str(json.loads(l).get("image_uid")) for l in open(p) if '"caption"' in l} if os.path.exists(p) else set()
n=set(new.image_uid.astype(str)); o=set(old.image_uid.astype(str))
rep={"selected_now":len(n),"selected_before":len(o),"kept_from_the_stale_selection":len(n&o),
     "dropped_as_irrelevant":len(o-n),"frames_new_to_this_selection":len(n-o),
     **{f"already_captioned_{m}":len(n&d) for m,d in done.items()},
     **{f"to_caption_{m}":len(n-d) for m,d in done.items()}}
print("[reselect] "+json.dumps(rep))
json.dump(rep, open(f"{S}/conv_reuse_rebuilt.json","w"), indent=1)
PY
date '+%F %H:%M rebuilt' > "$STORE/conv_selection.marker"
say "=== [3] relaunching the scene backfill on the rebuilt atoms + re-selected frames ==="
systemctl --user reset-failed scene-backfill-conv 2>/dev/null
systemd-run --user -p ManagedOOMPreference=avoid --unit scene-backfill-conv --working-directory="$REPO" \
  /usr/bin/bash scripts/one_off/_run_scene_backfill_conv.sh >/dev/null 2>&1 \
  && say "scene-backfill-conv relaunched" || say "WARNING: could not relaunch scene-backfill-conv"
say "=== BADGES + RE-SELECTION DONE ==="
