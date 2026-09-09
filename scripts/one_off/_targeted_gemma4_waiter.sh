#!/usr/bin/env bash
# gemma4 targeted-caption lane on the 5090 (user 2026-09-09 ~19:00: "Queue Gemma on the 5090, that's the reference model").
# The gemma4 vLLM server needs the 5090 EXCLUSIVELY (~39 h at the August rate). It must not pre-empt the ViT-L geometry
# battery's Leiden stage nor cut the screener off ~4 h from its end, so: wait for the battery marker AND the screener unit
# to be inactive, then launch the caption driver (MODELS=gemma4) through the gate.
set -u; cd /home/jubooz/landscape_signatures
L=v2_data/logs/targeted_captions.log; say(){ echo "[gemma4-waiter $(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
say "armed: waiting for VITL_GEOMETRY_BATTERY_DONE + screener inactive"
while :; do
  if [ -f graph_pipeline/outputs_v2_vitl/VITL_GEOMETRY_BATTERY_DONE.marker ] && ! systemctl --user is-active --quiet exp-screen-g0; then break; fi
  sleep 120
done
say "conditions met — launching targeted-captions (MODELS=gemma4, GPU 0)"
systemctl --user reset-failed targeted-captions 2>/dev/null
systemd-run --user --unit=targeted-captions -p ManagedOOMPreference=avoid --working-directory=/home/jubooz/landscape_signatures \
  --setenv=TOP=300 --setenv=MODELS=gemma4 --setenv=CONC=6 \
  /usr/bin/bash scripts/one_off/_gated_run.sh 45 targeted-captions /usr/bin/bash scripts/one_off/_run_targeted_captions.sh
