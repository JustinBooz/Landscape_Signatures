#!/usr/bin/env bash
# Second copy of the frozen Biel bundle on EXTERNAL_2 (user 2026-10-15: the new drive has space) so a second concurrent fit can read from its
# own drive. rsync is resumable; afterwards the copy is verified file by file against the bundle's manifest (sha256) with the frozen
# tools' verify routine. The original on EXTERNAL_1 is never written. No fit is launched.
SRC=/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle
DST=/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy; LOG=/home/jubooz/landscape_signatures/v2_data/biel_field_engineering_20261014_r3/logs/bundle_copy.log
say(){ echo "[copy $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
mkdir -p "$DST"; say "rsync start ($(du -sh "$SRC" 2>/dev/null | cut -f1))"
nice -n 10 ionice -c2 -n7 rsync -a --info=progress2 --no-inc-recursive "$SRC/" "$DST/" >> "$LOG" 2>&1; rc=$?; say "rsync rc=$rc"; [ $rc = 0 ] || exit $rc
say "verifying the copy against manifest.json (sha256 of every file)"
cd /home/jubooz/landscape_signatures/v2_data/biel_full_local_20261013_r2/tools && /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - "$DST" >> "$LOG" 2>&1 <<'PYEOF'
import sys, json, time
from common import verified_manifest, sha
root = sys.argv[1]; t0 = time.time(); man = verified_manifest(root, full=True)
print(json.dumps(dict(status='copy_verified', files=len(man['files']), seconds=time.time() - t0, manifest_sha256=sha(root + '/manifest.json'))))
PYEOF
rc=$?; say "verify rc=$rc"; say "COPY DONE"
