#!/usr/bin/env bash
# Rebuild the SCENE-side regional atoms on the CONVERGED 7B dictionary, then the FD-lineage arm, then re-select the
# caption frames from the rebuilt atoms (user 2026-09-19 23:42: "Don't finish the captions on irrelevant frames").
#
# Why this exists: `_run_scene_backfill_conv.sh` passed --force only to `fields`, and every other s39 step skips when
# its output exists, so on 2026-09-18 21:20–21:40 `membership`, `classify`, `motifs` and `terms` all printed
# "SKIP (exists)" and kept their 2026-09-05 / 09-11 values from the PRE-convergence dictionary. The FD arm's own guard
# compares two files that both predate convergence, so it was skipped outright and is still dated 2026-09-12. The
# 236,068-frame caption selection was therefore drawn from pre-convergence atoms; the lanes working through it were
# stopped at 23:44 and this rebuilds the inputs before any further captioning.
# CPU only. Single-threaded BLAS (repeated rc=139 on oversubscribed lanes). Every step forced. Never edit while running.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; W=$REPO/scripts/one_off/s39_conv_run.py
LOG=$REPO/v2_data/logs/scene_atoms_rebuild_conv.log
RA=$REPO/graph_pipeline/outputs_v2_7b/regional_atoms; RAFD=${RA}_fd
STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LANDSCAPE_VARIANT=7b_v2
say(){ echo "[scene-atoms $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ say "ABORT: $1"; exit 1; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
say "=== rebuild on the converged 7B dictionary: every step FORCED ==="
for step in fields membership classify motifs terms report; do
  say "--- s39 $step (forced) ---"
  gate 40 "s39-rebuild-$step" env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39 $step --force >>"$LOG" 2>&1 || die "s39 $step"
done
say "zone atoms rebuilt: membership $(date -r $RA/membership.parquet '+%m-%d %H:%M')"
say "--- s39-fd build + run (45-lineage map, converged atoms) ---"
rm -rf "$RAFD"
gate 30 s39fd-rebuild-build env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39fd build >>"$LOG" 2>&1 || die "s39fd build"
gate 40 s39fd-rebuild-run   env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39fd run   >>"$LOG" 2>&1 || die "s39fd run"
say "FD arm rebuilt: membership $(date -r $RAFD/membership.parquet '+%m-%d %H:%M')"
# --- re-select the caption frames from the REBUILT atoms; captions already written are reused by uid
say "--- caption re-selection on the rebuilt atoms ---"
for f in sample frames; do [ -f "$STORE/$f.parquet" ] && cp -a "$STORE/$f.parquet" "$STORE/${f}_staleatoms_2026-09-19.parquet"; done
rm -f "$STORE/images_manifest.parquet" "$STORE/extract_report.json" "$STORE/TARGETED_CAPTIONS_DONE.marker" \
      "$STORE/caption_terms_cache.parquet" "$STORE/conv_selection.marker"
gate 30 s40sel-rebuild env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s40_targeted_caption_select.py \
      --top 300 --store "$STORE" --layer fd_region --atoms-dir "$RAFD" --campaign fd_atoms >>"$LOG" 2>&1 || die "caption re-selection"
$PY - >>"$LOG" 2>&1 <<'PY'
import pandas as pd, json, os
S="/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/fd_atoms"
new=pd.read_parquet(f"{S}/frames.parquet"); old=pd.read_parquet(f"{S}/frames_staleatoms_2026-09-19.parquet")
done={}
for m in ("molmo2","gemma4"):
    p=f"{S}/captions/arm-empty_{m}.jsonl"
    done[m]={json.loads(l).get("image_uid") for l in open(p) if '"caption"' in l} if os.path.exists(p) else set()
n=set(new.image_uid.astype(str)); o=set(old.image_uid.astype(str))
rep={"selected_now":len(n),"selected_before":len(o),"kept_from_the_stale_selection":len(n&o),
     "dropped_as_irrelevant":len(o-n),"new_frames":len(n-o),
     **{f"already_captioned_{m}":len(n&{str(x) for x in d}) for m,d in done.items()},
     **{f"to_caption_{m}":len(n)-len(n&{str(x) for x in d}) for m,d in done.items()}}
print("[reselect] "+json.dumps(rep))
json.dump(rep, open(f"{S}/conv_reuse_rebuilt.json","w"), indent=1)
PY
date '+%F %H:%M rebuilt' > "$STORE/conv_selection.marker"
say "=== SCENE ATOMS REBUILT AND CAPTIONS RE-SELECTED — caption lanes are launched separately ==="
