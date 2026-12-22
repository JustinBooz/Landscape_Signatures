#!/usr/bin/env bash
# Continuation of the Biel field campaign's 5090 lane after repeated transient CRC-32 read faults from the EXTERNAL_2 copy
# (prod_frozen_v3_heads 2026-10-15 16:48; prod_joint 2026-10-16 02:52 and 04:21; the copy itself re-verified clean from disk
# at 17:12, so each fault is a read, not the data). The resume driver (_run_campaign_5090_resume_20261015.sh) allows three
# attempts per chain and stops after them. This unit waits until that driver has exited, then: if prod_joint is not
# complete, continues it with the campaign's exact chain command (exact checkpoint resume, same card lock, memory gate and
# binding; the bundle copy is part of the fit's binding identity, so the chain stays on the copy) for up to six further
# attempts; afterwards, if the campaign has not written CAMPAIGN DONE, reruns the campaign script, which skips finished
# chains and runs the inference smoke test and the receipt. Nothing is launched while the resume driver is still running.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; CAMP=$R/v2_data/biel_field_campaign_20261015; LOG=$CAMP/logs/campaign.log
COPY=/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy; U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef
say(){ echo "[campaign $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
done_chain(){ [ -f "$CAMP/fits/$1/status.json" ] && /usr/bin/grep -q fit_complete "$CAMP/fits/$1/status.json" && [ -f "$CAMP/evaluation/$1/scores.json" ] && [ -f "$CAMP/export/$1/api.json" ]; }
cd $R
while systemctl --user is-active --quiet biel-field-campaign-5090-resume-20261015.service; do sleep 60; done
say "resume driver exited (continuation unit taking over)"
run=prod_joint; v=joint; rc=0
for attempt in 4 5 6 7 8 9; do
  if done_chain "$run"; then break; fi
  export GPU_UUID=$U5090 BIEL_FIELD_BUNDLE=$COPY
  say "start $run ($v) on 5090 from the EXTERNAL_2 copy (continuation, attempt $attempt)"
  bash scripts/biel_field/_run_chain_4090_20261014.sh "$CAMP" "$v" "$run" production >> "$CAMP/logs/chain_$run.driver.log" 2>&1; rc=$?
  say "end $run rc=$rc (attempt $attempt)"; [ $rc = 0 ] && break
  sleep 60
done
done_chain "$run" || { say "$run still incomplete after attempt $attempt; continuation stops"; exit 1; }
if /usr/bin/grep -q "CAMPAIGN DONE" "$LOG"; then say "campaign already finished; nothing to do"; exit 0; fi
while systemctl --user is-active --quiet biel-field-campaign-20261015.service; do sleep 60; done
say "rerunning the campaign script for the inference smoke test and the receipt (continuation unit)"
exec bash scripts/biel_field/_run_campaign_20261015.sh
