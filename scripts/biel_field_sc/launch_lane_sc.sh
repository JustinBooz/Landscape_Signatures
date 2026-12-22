#!/usr/bin/env bash
# Production launch of ONE lane of the shared / campaign generation. NOT EXECUTED during engineering: left for review and an explicit launch
# decision. Preflight (fails closed): EXTERNAL_2 mounted with >= 50 GiB free; every file of the source manifest unchanged; the r3 baseline
# digests of the recipe unchanged; no r3 production unit active; one owner per lane (flock). Then the lane driver runs under the shared gate.
# PREFLIGHT_ONLY=1 runs every check and exits without creating the output folder or starting anything (safe to run at any time).
#   systemd-run --user --unit=biel-field-sc-production-A --collect -p ManagedOOMPreference=avoid bash scripts/biel_field_sc/launch_lane_sc.sh A
#   systemd-run --user --unit=biel-field-sc-production-B --collect -p ManagedOOMPreference=avoid bash scripts/biel_field_sc/launch_lane_sc.sh B
set -u
LANE=${1:?lane A | B}; R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
case $LANE in A|B) ;; *) echo "lane A | B" >&2; exit 2;; esac
OUT=/media/jubooz/EXTERNAL_2/biel_field_shared_campaign_production_20261020; MAN=$R/v2_data/biel_field_shared_campaign_20261020_r2/source_manifest.json
mountpoint -q /media/jubooz/EXTERNAL_2 || { echo "preflight: EXTERNAL_2 not mounted" >&2; exit 2; }
free=$(df -BG --output=avail /media/jubooz/EXTERNAL_2 | tail -n 1 | tr -dc 0-9); [ "$free" -ge 50 ] || { echo "preflight: EXTERNAL_2 has ${free} GiB free (< 50)" >&2; exit 2; }
$PY - "$MAN" <<'PYEOF' || { echo "preflight: source manifest check failed" >&2; exit 2; }
import hashlib, json, sys
m = json.load(open(sys.argv[1])); bad = []
for p, h in m['files'].items():
    d = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    if d != h: bad.append(p)
r = json.load(open(m['recipe'])); B = r['inputs']['baseline']
for k, p in B['files'].items():
    p = p if p.startswith('/') else '/home/jubooz/landscape_signatures/' + p
    if hashlib.sha256(open(p, 'rb').read()).hexdigest() != B['sha256'][k]: bad.append(p)
if bad: print('changed:', bad); sys.exit(1)
print('preflight: %d source files and %d baseline files unchanged' % (len(m['files']), len(B['files'])))
PYEOF
for u in biel-field-ms-r3-production-A biel-field-ms-r3-production-B; do systemctl --user is-active --quiet $u.service && { echo "preflight: $u is active" >&2; exit 2; }; done
[ "${PREFLIGHT_ONLY:-0}" = 1 ] && { echo "preflight passed (lane $LANE; EXTERNAL_2 ${free} GiB free); PREFLIGHT_ONLY: nothing created or started"; exit 0; }
mkdir -p $OUT; exec 7>"$OUT/.lane_$LANE.owner"; flock -n 7 || { echo "another owner runs lane $LANE" >&2; exit 2; }
cd $R && exec bash scripts/biel_field_sc/_run_sc.sh $LANE
