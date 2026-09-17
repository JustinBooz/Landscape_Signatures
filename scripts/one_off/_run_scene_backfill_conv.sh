#!/usr/bin/env bash
# Scene-dictionary backfill on the CONVERGED 7B fit + the ADOPTED 45-lineage map (user 2026-09-17 14:55
# "and the caption backfill and molmo completion inherit the results of the 7B dictionary and are queued?").
# Waits for: the three 7B COOLED markers and the converged corpus codes; the adopted (fixed-key) 45-lineage map.
# Then, each stage skip-if-done, every heavy step through the memory gate:
#   [1] zone-level regional atoms rebuilt on the converged dictionary (s39 via the runtime tag wrapper)
#   [2] FD-lineage arm rebuilt on the 45-lineage map (s39_fd build → run)
#   [3] lineage-atom caption RE-SELECTION on the new atoms (frames already captioned are reused: the lane skips
#       any uid already in the store's jsonl — this is the molmo2 completion + gemma4 top-up, not a fresh pass)
#   [4] caption lanes (molmo2, gemma4) on the fd_atoms store
#   [5] terms forced on the enlarged caption union + montages
#   [6] s47 region profiles on the 45 persistent lineages
# Never edit while running. GPU steps yield to the region caption backfill through the gate.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; W=$REPO/scripts/one_off/s39_conv_run.py
LOG=$REPO/v2_data/logs/scene_backfill_conv.log; I=$REPO/graph_pipeline/outputs_v2_7b/interrogation
CODES=$I/sae_native4096conv_m32768_k64_codes.npz; STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
RA=$REPO/graph_pipeline/outputs_v2_7b/regional_atoms; RAFD=${RA}_fd
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 LANDSCAPE_VARIANT=7b_v2
say(){ echo "[scene-backfill $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die(){ say "ABORT: $1"; exit 1; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
for s in "" _seed1 _seed2; do
  until [ -f "$I/sae_native4096conv_m32768_k64${s}_COOLED" ]; do say "waiting for the 7B COOLED marker${s:-  (seed 0)}"; sleep 900; done
done
until [ -s "$CODES" ]; do say "waiting for the converged 7B corpus codes"; sleep 900; done
say "converged 7B dictionary ready: $(for s in '' _seed1 _seed2; do echo -n "e$(cat $I/sae_native4096conv_m32768_k64${s}_COOLED) "; done)"
NL=$($PY -c "import pandas as pd; c=pd.read_parquet('$REPO/graph_pipeline/outputs_v2_7b/content_regions/persistence/FD/cells_persistent.parquet'); print(c[c.lineage>=0].lineage.nunique())")
say "adopted lineage map: $NL lineages"
# [1] zone-level atoms on the converged dictionary
if [ ! -f "$RA/membership.parquet" ] || [ "$CODES" -nt "$RA/membership.parquet" ]; then
  for step in fields membership classify motifs terms report; do
    say "=== s39 $step (converged) ==="
    extra=""; [ "$step" = fields ] && extra="--force"
    gate 40 "s39-conv-$step" env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39 $step $extra >>"$LOG" 2>&1 || die "s39 $step"
  done
fi
# [2] FD-lineage arm on the 45-lineage map
if [ ! -f "$RAFD/membership.parquet" ] || [ "$RA/membership.parquet" -nt "$RAFD/membership.parquet" ]; then
  rm -rf "$RAFD"; say "=== s39-fd build + run (45-lineage map, converged dictionary) ==="
  gate 30 s39fd-conv-build env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39fd build >>"$LOG" 2>&1 || die "s39fd build"
  gate 40 s39fd-conv-run env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39fd run >>"$LOG" 2>&1 || die "s39fd run"
fi
# [3] caption re-selection on the new lineage atoms (keeps every caption already in the store)
if [ ! -f "$STORE/conv_selection.marker" ]; then
  say "=== re-selecting the lineage-atom caption frames on the converged atoms ==="
  [ -f "$STORE/sample.parquet" ] && cp -a "$STORE/sample.parquet" "$STORE/sample_e40.parquet"
  [ -f "$STORE/frames.parquet" ] && cp -a "$STORE/frames.parquet" "$STORE/frames_e40.parquet"
  rm -f "$STORE/images_manifest.parquet" "$STORE/extract_report.json" "$STORE/TARGETED_CAPTIONS_DONE.marker" "$STORE/caption_terms_cache.parquet"
  gate 30 s40sel-conv env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s40_targeted_caption_select.py --top 300 --store "$STORE" --layer fd_region --atoms-dir "$RAFD" --campaign fd_atoms >>"$LOG" 2>&1 || die "caption re-selection"
  $PY - <<'PY' >>"$LOG" 2>&1 || die "caption reuse report"
import pandas as pd, os, json
S=os.environ.get("STORE") or "/home/jubooz/landscape_signatures/v2_data/caption_campaign/targeted/fd_atoms"
new=pd.read_parquet(f"{S}/frames.parquet"); old=pd.read_parquet(f"{S}/frames_e40.parquet") if os.path.exists(f"{S}/frames_e40.parquet") else new.iloc[:0]
done=set()
for m in ("molmo2","gemma4"):
    p=f"{S}/captions/arm-empty_{m}.jsonl"
    if os.path.exists(p):
        import json as j
        done |= {j.loads(l).get("image_uid") for l in open(p) if '"caption"' in l}
reuse=int(new.image_uid.isin(done).sum())
print(f"[reuse] new selection {len(new):,} frames; already captioned {reuse:,} ({reuse/max(len(new),1):.1%}); to caption {len(new)-reuse:,}")
json.dump({"selected":int(len(new)),"reused":reuse,"to_caption":int(len(new)-reuse)}, open(f"{S}/conv_reuse.json","w"), indent=1)
PY
  date '+%F %H:%M conv' > "$STORE/conv_selection.marker"
fi
# [4] caption lanes (molmo2 completion + gemma4 top-up) — the registered driver, skip-by-uid
if [ ! -f "$STORE/TARGETED_CAPTIONS_DONE.marker" ]; then
  say "=== caption lanes on the converged lineage-atom selection ==="
  env CAPTION_STORE="$STORE" MODELS="molmo2 gemma4" /usr/bin/bash scripts/one_off/_run_targeted_captions.sh >>"$LOG" 2>&1 || die "caption lanes"
fi
# [5] terms on the enlarged union + montages
say "=== s39-fd terms (forced) + montages ==="
gate 40 s39fd-conv-terms env S39_FD_FORCE_TERMS=1 CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39fd run >>"$LOG" 2>&1 || die "s39fd terms"
gate 20 s39fd-conv-montages env CUDA_VISIBLE_DEVICES= nice -n 10 $PY $W s39fd montages >>"$LOG" 2>&1 || say "montages rc!=0 (non-fatal)"
# [6] profiles on the adopted lineages
say "=== s47 profiles (FD persistent, $NL lineages) ==="
gate 20 s47-conv env CUDA_VISIBLE_DEVICES= nice -n 10 $PY graph_pipeline/s47_region_profiles.py --frame FD --persistent >>"$LOG" 2>&1 || die "s47 profiles"
say "=== SCENE BACKFILL ON THE CONVERGED DICTIONARY DONE ==="
