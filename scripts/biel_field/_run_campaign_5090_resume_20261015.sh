#!/usr/bin/env bash
# Resume of the Biel field campaign's 5090 production lane after prod_frozen_v3_heads failed 2026-10-15 16:48:20 with
# `zipfile.BadZipFile: Bad CRC-32 for file '2/al_q.npy'` while reading a teacher archive from the EXTERNAL_2 copy; the
# campaign's lane `chain 5090 frozen_v3_heads ... && chain 5090 $OTHER ...` therefore never started the second chain. The
# campaign unit (biel-field-campaign-20261015.service) keeps running the 4090 lane and is not touched. This driver:
#  1. verifies the copy from disk (page cache evicted per file) against manifest.json; any mismatching file is recopied
#     from the frozen bundle on EXTERNAL_1 (never written) and re-verified from disk;
#  2. resumes prod_frozen_v3_heads exactly from latest.pt and then runs prod_<other share> with the campaign's exact
#     chain command, environment and logs (card lock, memory gate, binding), at most 3 attempts per chain;
#  3. once the campaign unit has exited, reruns the campaign script, which skips finished chains and runs the inference
#     smoke test and the receipt.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; CAMP=$R/v2_data/biel_field_campaign_20261015; LOG=$CAMP/logs/campaign.log
COPY=/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy; SRC=/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle
U5090=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef
say(){ echo "[campaign $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
done_chain(){ [ -f "$CAMP/fits/$1/status.json" ] && /usr/bin/grep -q fit_complete "$CAMP/fits/$1/status.json" && [ -f "$CAMP/evaluation/$1/scores.json" ] && [ -f "$CAMP/export/$1/api.json" ]; }
chain5090(){ # chain5090 <variant> <run>: the campaign's chain() for the 5090, with up to 3 attempts (each an exact checkpoint resume)
  local v=$1 run=$2 attempt rc; shift 2
  for attempt in 1 2 3; do
    if done_chain "$run"; then say "skip $run (complete)"; return 0; fi
    export GPU_UUID=$U5090 BIEL_FIELD_BUNDLE=$COPY
    say "start $run ($v) on 5090 from the EXTERNAL_2 copy (resume driver, attempt $attempt)"
    bash scripts/biel_field/_run_chain_4090_20261014.sh "$CAMP" "$v" "$run" production "$@" >> "$CAMP/logs/chain_$run.driver.log" 2>&1; rc=$?
    say "end $run rc=$rc (attempt $attempt)"; [ $rc = 0 ] && return 0
    sleep 60
  done
  return 1
}
cd $R
# 1. the copy, verified from disk
V=$CAMP/logs/copy_verify_from_disk_20261015.json; VL=$CAMP/logs/copy_verify_from_disk_20261015.log
say "verifying the EXTERNAL_2 copy from disk (page cache evicted) against manifest.json"
nice -n 10 $PY -u scripts/biel_field/verify_copy_from_disk_20261015.py --root "$COPY" --procs 3 --report "$V" >> "$VL" 2>&1; rc=$?
say "copy verification rc=$rc: $(tail -n 1 "$VL")"
if [ $rc = 3 ]; then
  BAD=$CAMP/logs/copy_verify_mismatches_20261015.txt
  $PY -c "import json; [print(m['file']) for m in json.load(open('$V'))['mismatches']]" > "$BAD"
  say "recopying $(wc -l < "$BAD") file(s) from the frozen bundle on EXTERNAL_1"
  while read -r f; do cp --preserve=timestamps "$SRC/$f" "$COPY/$f" || { say "recopy failed: $f"; exit 1; }; done < "$BAD"
  sync
  nice -n 10 $PY -u scripts/biel_field/verify_copy_from_disk_20261015.py --root "$COPY" --procs 1 --only "$BAD" --report "$CAMP/logs/copy_verify_recheck_20261015.json" >> "$VL" 2>&1; rc=$?
  say "recopied file(s) re-verified from disk rc=$rc"; [ $rc = 0 ] || exit 1
elif [ $rc != 0 ]; then say "copy verification failed (rc $rc); 5090 lane not resumed"; exit 1; fi
# 2. the 5090 lane
PRIMARY=$($PY -c "import json; print(json.load(open('$CAMP/decisions/stage_A.json'))['decision'])")
case $PRIMARY in joint) OTHER=geo_detached;; geo_detached) OTHER=joint;; *) say "unexpected primary $PRIMARY"; exit 2;; esac
chain5090 frozen_v3_heads prod_frozen_v3_heads || { say "prod_frozen_v3_heads failed 3 attempts; 5090 lane stops"; exit 1; }
chain5090 $OTHER prod_$OTHER || { say "prod_$OTHER failed 3 attempts; 5090 lane stops"; exit 1; }
say "5090 lane complete (resume driver)"
# 3. the campaign's own finish (smoke test + receipt) once its unit has exited; finished chains are skipped
while systemctl --user is-active --quiet biel-field-campaign-20261015.service; do sleep 300; done
say "campaign unit exited; rerunning the campaign script for the inference smoke test and the receipt"
exec bash scripts/biel_field/_run_campaign_20261015.sh
