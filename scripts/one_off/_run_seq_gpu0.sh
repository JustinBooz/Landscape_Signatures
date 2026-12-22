#!/usr/bin/env bash
# GPU 0 (5090) sequencer, 2026-09-21: the gemma4 half of the scene backfill, run beside molmo2 on the other card
# (standing ruling 2026-09-18 "No just run Gemma on the 5090").
#   [1] wait for the V-JEPA2 scene-dictionary fit to release the card (either unit name: -vjepa2 or -vjepa2b)
#   [2] identity check on the freshly extracted scene images, run HERE on GPU 0 if it has not passed yet
#       (revised 17:10: before this, only the GPU 1 chain ran it, days behind the AIM fit, so the 5090 would have sat
#       idle waiting for it). Same env and call as stage [2] of _run_targeted_captions.sh; the certificate must be newer
#       than the extraction report and pass (median >= 0.98, min >= 0.90), else nothing is captioned (audit F16).
#       The scene backfill driver later finds the passing certificate and skips its own identity stage.
#   [3] the gemma4 scene lane on GPU 0
set -u
REPO=/home/jubooz/landscape_signatures; cd "$REPO" || exit 1
LOG=$REPO/v2_data/logs/seq_gpu0.log; FD=$REPO/v2_data/caption_campaign/targeted/fd_atoms
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
export CAPTION_STORE=$FD CAPTION_SAMPLE=$FD/sample.parquet LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
       PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
say(){ echo "[seq-gpu0 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
passed(){ [ -s "$FD/identity_check.json" ] && [ -s "$FD/extract_report.json" ] && [ "$FD/identity_check.json" -nt "$FD/extract_report.json" ] \
          && python3 -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$FD/identity_check.json"; }
vj_active(){ systemctl --user is-active --quiet sae-scene-conv-vjepa2 || systemctl --user is-active --quiet sae-scene-conv-vjepa2b; }
free0(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' '; }
w=0
while vj_active || [ "$(free0)" -lt 20000 ]; do
  [ $((w % 3600)) -eq 0 ] && echo "[seq-gpu0 $(date '+%m-%d %H:%M:%S')]   [1] waiting: vjepa2 fit $(vj_active && echo active || echo done), GPU 0 free $(free0) MiB (${w}s)" >> "$LOG"
  sleep 120; w=$((w + 120))
done
[ -s "$FD/extract_report.json" ] || { say "ABORT: no extraction report — the scene images are not extracted"; exit 2; }
if passed; then say "[2] identity PASS already present — skip"; else
  say "=== [2] identity check on the fresh scene images, GPU 0 ==="
  /usr/bin/bash scripts/one_off/_gated_run.sh 40 identity-fd-gpu0 env CUDA_VISIBLE_DEVICES=0 \
    /usr/bin/bash -c "cd graph_pipeline && $PY s30_identity_check.py" >>"$LOG" 2>&1 || { say "ABORT: identity check crashed"; exit 3; }
  passed || { say "ABORT: identity check FAILED or stale — nothing captioned (F16 class): $(tr -d '\n ' < $FD/identity_check.json 2>/dev/null)"; exit 4; }
  say "[2] identity PASS: $(tr -d '\n ' < $FD/identity_check.json)"
fi
say "=== [3] gemma4 scene lane on GPU 0 ==="
/usr/bin/bash scripts/one_off/_run_gemma4_fd_atoms_5090.sh >>"$LOG" 2>&1 && say "gemma4 scene lane rc=0" || say "WARNING: gemma4 scene lane rc!=0"
say "=== SEQ-GPU0 DONE ==="
