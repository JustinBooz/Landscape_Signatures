#!/usr/bin/env bash
# Everything the convergence pre-registration (§3) still owes, on the CPU side, in dependency order
# (user 2026-09-19 23:40: "queue everything that needs to be done just do it").
# Waits for `scene-atoms-rebuild` to finish, then relaunches the scene backfill (which now finds rebuilt atoms and a
# re-selected caption set, so it goes straight to the caption delta, the forced FD terms and the s47 profiles), and
# runs the remaining CPU instruments in order. Each item is non-fatal: a failure is logged and the queue continues.
#   [1] s37b channel-B split-half validation on the converged region codes   (prereg §3, region list)
#   [2] ViT-L regional arm on the converged config + s39h naming join        (prereg §3, "the ViT-L regional arm and its naming")
#   [3] s42 DINO.txt atom pass on the converged scene codes                  (prereg §3, scene list)
# Note on [1]: defect F20 withdrew the VALIDATED-NAME COUNT this instrument produced; the run is kept because the
# prereg names it and s39h consumes its ranking, and its count must not be reported as naming evidence.
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
LOG=$REPO/v2_data/logs/conv_queue_cpu.log
say(){ echo "[conv-queue $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gate(){ /usr/bin/bash scripts/one_off/_gated_run.sh "$1" "$2" "${@:3}"; }
w=0
while systemctl --user is-active --quiet scene-atoms-rebuild; do
  [ $((w % 1800)) -eq 0 ] && echo "[conv-queue $(date '+%m-%d %H:%M:%S')]   waiting for scene-atoms-rebuild (${w}s)" >> "$LOG"
  sleep 60; w=$((w + 60))
done
STORE=$REPO/v2_data/caption_campaign/targeted/fd_atoms
if [ -f "$STORE/conv_selection.marker" ] && [ -f "$REPO/graph_pipeline/outputs_v2_7b/regional_atoms_fd/membership.parquet" ]; then
  say "rebuild done; relaunching the scene backfill on the rebuilt atoms + re-selected frames"
  systemctl --user reset-failed scene-backfill-conv 2>/dev/null
  systemd-run --user -p ManagedOOMPreference=avoid --unit scene-backfill-conv --working-directory="$REPO" \
    /usr/bin/bash scripts/one_off/_run_scene_backfill_conv.sh >/dev/null 2>&1 \
    && say "scene-backfill-conv relaunched" || say "WARNING: could not relaunch scene-backfill-conv"
else
  say "WARNING: the rebuild did not leave a re-selection — scene backfill NOT relaunched"
fi
# [1] channel-B validation on the converged codes
# [1] s37b DISABLED 2026-09-21 (audit F26): its bar was withdrawn by F20; see _run_region_captions_conv.sh.
say "[1] s37b skipped: its bar was withdrawn by F20 (F26)"
# [2] ViT-L regional arm on the converged region dictionary, then the naming join
say "=== [2] ViT-L regional arm (conv) ==="
gate 40 s39-vitl-conv env S39_CONFIG=lattice8_vitl_m32768_k64_s0_conv \
  S39_OUT=$REPO/graph_pipeline/outputs_v2_vitl/regional_atoms \
  /usr/bin/bash scripts/one_off/_run_s39_vitl_e20.sh >>"$LOG" 2>&1 \
  && say "ViT-L arm rc=0" || say "WARNING: ViT-L arm rc!=0"
say "=== [2b] s39h naming join (conv channel B) ==="
gate 30 s39h-conv env S36_TAG=conv CUDA_VISIBLE_DEVICES= nice -n 10 \
  $PY graph_pipeline/s39h_vitl_naming.py >>"$LOG" 2>&1 && say "s39h rc=0" || say "WARNING: s39h rc!=0"
# [3] DINO.txt atom pass on the converged scene dictionary
say "=== [3] s42 DINO.txt atom pass (conv scene codes) ==="
gate 40 s42-conv env SCENE_TAG=native4096conv CUDA_VISIBLE_DEVICES= nice -n 10 \
  $PY graph_pipeline/s42_dinotxt_atom_pass.py run >>"$LOG" 2>&1 && say "s42 rc=0" || say "WARNING: s42 rc!=0"
say "=== CPU QUEUE DONE — the scene backfill owns the caption delta, the FD terms and the s47 profiles ==="
