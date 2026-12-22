#!/usr/bin/env bash
# Wait for a GPU with >= 8 GB free (3 samples / 40 s), then build the text matrix there; retry on failure.
set -u; cd /home/jubooz/landscape_signatures; LOG=v2_data/logs/text_matrix.log
say(){ echo "[text-matrix-wait $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
for attempt in $(seq 1 60); do
  [ -f /home/jubooz/landscape_signatures/v2_data/.gpu1_allowed ] && GPUS="0 1" || GPUS="0"
  for g in $GPUS; do m=999999; for k in 1 2 3; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g | tr -d ' '); [ "${f:-0}" -lt "$m" ] && m=${f:-0}; [ $k -lt 3 ] && sleep 20; done
    if [ "$m" -ge 8000 ]; then say "attempt $attempt on GPU $g (min free ${m} MiB)"; /usr/bin/bash scripts/one_off/_run_text_matrix.sh $g; [ -f graph_pipeline/outputs_v2_vitl/region_terms/text_patch_matrix.npy ] && { say "DONE"; exit 0; }; fi
  done
  say "no GPU with >= 8 GB free; waiting 300 s"; sleep 300
done
say "ABORT"; exit 1
