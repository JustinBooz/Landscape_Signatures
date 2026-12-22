#!/usr/bin/env bash
# Biel field training campaign (user ruling 2026-10-15: launch as soon as possible with the sequencing that finishes soonest; ports fixed):
# stage A on spatial-patch fold 0 (matched frozen-heads control, gradient share 0.1 = joint, share 0 = geo_detached), the plan's decision,
# then production of the chosen variant and its three controls, all paired on both cards: the 4090 reads the frozen bundle on EXTERNAL_1,
# the 5090 reads the verified copy on EXTERNAL_2. Resumable: rerunning this script resumes every unfinished fit from its checkpoint and skips
# finished chains. Each chain goes through the memory gate and the per-card lock (scripts/biel_field/_run_chain_4090_20261014.sh).
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; CAMP=$R/v2_data/biel_field_campaign_20261015; mkdir -p "$CAMP/logs" "$CAMP/decisions"; LOG=$CAMP/logs/campaign.log
COPY=/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy; U4090=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310; U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef
say(){ echo "[campaign $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
done_chain(){ [ -f "$CAMP/fits/$1/status.json" ] && /usr/bin/grep -q fit_complete "$CAMP/fits/$1/status.json" && [ -f "$CAMP/evaluation/$1/scores.json" ] && [ -f "$CAMP/export/$1/api.json" ]; }
chain(){ # chain <card> <variant> <run> [extra fit args]
  local card=$1 v=$2 run=$3; shift 3
  if done_chain "$run"; then say "skip $run (complete)"; return 0; fi
  if [ "$card" = 5090 ]; then export GPU_UUID=$U5090 BIEL_FIELD_BUNDLE=$COPY; else export GPU_UUID=$U4090; unset BIEL_FIELD_BUNDLE; fi
  say "start $run ($v) on $card$( [ "$card" = 5090 ] && echo ' from the EXTERNAL_2 copy')"; bash scripts/biel_field/_run_chain_4090_20261014.sh "$CAMP" "$v" "$run" production "$@" >> "$CAMP/logs/chain_$run.driver.log" 2>&1; local rc=$?; say "end $run rc=$rc"; return $rc
}
cd $R
# 0. prerequisites: the verified bundle copy; the campaign's own inventory (binds development_folds.npz)
until [ -f "$COPY/verified_local.json" ] && ! systemctl --user is-active --quiet biel-field-bundle-copy-20261015.service; do say "waiting for the verified bundle copy"; sleep 120; done
say "bundle copy verified: $(/usr/bin/grep -c '"' "$COPY/verified_local.json") lines in its receipt"
[ -f "$CAMP/development_folds.npz" ] || { say "campaign inventory"; $PY -u scripts/biel_field/biel_field.py inventory --out "$CAMP" >> "$CAMP/logs/inventory.log" 2>&1 || exit 1; }
# 1. stage A (spatial-patch fold 0, 12-epoch cap, held-out fold = stop-rule set): 4090: joint then control; 5090: detached
( chain 4090 joint A_share0.1 --epochs 12 --territory-fold 0 && chain 4090 frozen_v3_heads A0_control --epochs 12 --territory-fold 0 ) & J1=$!
( chain 5090 geo_detached A_share0 --epochs 12 --territory-fold 0 ) & J2=$!
wait $J1; r1=$?; wait $J2; r2=$?; [ $r1 = 0 ] && [ $r2 = 0 ] || { say "stage A incomplete (rc $r1 $r2); rerun to resume"; exit 1; }
# 2. decision
$PY scripts/biel_field/stage_decision.py --campaign "$CAMP" --stage A --control A0_control --candidates A_share0.1=joint A_share0=geo_detached --simpler geo_detached > "$CAMP/decisions/stage_A.stdout" 2>&1; rc=$?; say "stage A decision rc=$rc: $(cat "$CAMP/decisions/stage_A.stdout" | tail -1)"
[ $rc = 0 ] || { say "no production variant selected; campaign stops here"; exit 2; }
PRIMARY=$($PY -c "import json; print(json.load(open('$CAMP/decisions/stage_A.json'))['decision'])"); say "production primary: $PRIMARY"
case $PRIMARY in joint) OTHER=geo_detached;; geo_detached) OTHER=joint;; *) say "unexpected primary $PRIMARY"; exit 2;; esac
# 3. production: full training rows, stop rule v2, full validation evaluation; primary + no_language_distillation on the 4090, frozen heads + the other share on the 5090
( chain 4090 $PRIMARY prod_$PRIMARY && chain 4090 no_language_distillation prod_no_language_distillation ) & J1=$!
( chain 5090 frozen_v3_heads prod_frozen_v3_heads && chain 5090 $OTHER prod_$OTHER ) & J2=$!
wait $J1; r1=$?; wait $J2; r2=$?; [ $r1 = 0 ] && [ $r2 = 0 ] || { say "production incomplete (rc $r1 $r2); rerun to resume"; exit 1; }
OMP_NUM_THREADS=4 $PY scripts/biel_field/inference_smoke.py --run prod_$PRIMARY --out "$CAMP" >> "$CAMP/logs/smoke.log" 2>&1; say "inference smoke rc=$?"
$PY scripts/biel_field/write_receipt.py --out "$CAMP" --generation biel_field_campaign_20261015 >> "$CAMP/logs/receipt.log" 2>&1; say "receipt rc=$?"
say "CAMPAIGN DONE: primary $PRIMARY, controls no_language_distillation frozen_v3_heads $OTHER"
