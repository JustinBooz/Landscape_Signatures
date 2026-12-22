#!/usr/bin/env bash
# Production launch of ONE lane of the joint visual / geographic field. NOT EXECUTED during engineering: a production run needs a separate
# user authorisation, recorded as AUTH (below) with production_launch_authorized: true; without it the wrapper refuses (exit 2) unless
# PREFLIGHT_ONLY=1, which runs every check and creates or starts nothing (safe at any time). Preflight (fails closed): EXTERNAL_2 mounted with
# >= 100 GiB free; every file of the generation's source manifest unchanged; arm A's final bundle digests unchanged; the cell store complete,
# not bounded and equal to its recorded digest; no earlier Biel production unit active; one owner per lane (flock). Resources are re-read at
# launch (card owners, host memory and pressure are reported); readiness is NOT a reservation of either card: card stages wait for the shared
# card lock and a free card at run time.
#   systemd-run --user --unit=biel-field-jf-production-A --collect -p ManagedOOMPreference=avoid bash scripts/biel_field_jf/launch_lane_jf.sh A
#   systemd-run --user --unit=biel-field-jf-production-B --collect -p ManagedOOMPreference=avoid bash scripts/biel_field_jf/launch_lane_jf.sh B
set -u
LANE=${1:?lane A | B}; R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
case $LANE in A|B) ;; *) echo "lane A | B" >&2; exit 2;; esac
GEN=${GEN:?GEN: the engineering generation folder whose source manifest the run binds}; MAN=$GEN/source_manifest.json
OUT=${OUT:-/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED}; AUTH=$R/v2_data/biel_joint_field_engineering_20261021/production_launch_authorization.json
mountpoint -q /media/jubooz/EXTERNAL_2 || { echo "preflight: EXTERNAL_2 not mounted" >&2; exit 2; }
free=$(df -BG --output=avail /media/jubooz/EXTERNAL_2 | tail -n 1 | tr -dc 0-9); [ "$free" -ge 100 ] || { echo "preflight: EXTERNAL_2 has ${free} GiB free (< 100)" >&2; exit 2; }
$PY - "$MAN" <<'PYEOF' || { echo "preflight: source / input check failed" >&2; exit 2; }
import hashlib, json, sys
from pathlib import Path
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
m = json.load(open(sys.argv[1])); bad = [p for p, h in m['files'].items() if sha(p) != h]
r = json.load(open(m['recipe'])); I = r['inputs']; S = Path(I['sc_out'])
for k, f in (('sc_pooled_sha256', 'pooled/pooled.json'), ('sc_receipt_sha256', 'engineering_receipt.json'), ('sc_final_done_sha256', 'logs/final.done')):
    if sha(S / f) != I[k]: bad.append(str(S / f))
cs = json.load(open(Path(r['cells']['store']) / 'identity.json'))
if cs.get('status') != 'complete' or cs.get('bounded'): bad.append('cell store incomplete or bounded')
if bad: print('changed or refused:', bad); sys.exit(1)
print('preflight: %d source files, arm A final bundle and the cell store record unchanged' % len(m['files']))
PYEOF
for v in BOUNDED_OK CERT_EXCLUDE SC_TEST RECEIPT_CMD CLI REC CERTPY; do [ -n "${!v:-}" ] && { echo "preflight: $v is set; a production lane runs only the bound defaults" >&2; exit 2; }; done
$PY $R/scripts/biel_field_jf/certification_jf.py --gen "$GEN" || { echo "preflight: generation $GEN does not validate" >&2; exit 2; }
echo "preflight resolution: $(cd $R && OUT=$OUT GEN=$GEN SHOW_CONFIG=1 bash scripts/biel_field_jf/_run_jf.sh $LANE | tr '\n' ' ')"
for u in biel-field-ms-r3-production-A biel-field-ms-r3-production-B biel-field-sc-production-A biel-field-sc-production-B; do systemctl --user is-active --quiet $u.service && { echo "preflight: $u is active" >&2; exit 2; }; done
echo "preflight resources: $(awk '/MemAvailable/{printf "host memory available %d GiB", $2/1048576}' /proc/meminfo); $(cat /proc/pressure/memory | head -n 1); card processes: $(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | tr '\n' ';')"
[ "${PREFLIGHT_ONLY:-0}" = 1 ] && { echo "preflight passed (lane $LANE; EXTERNAL_2 ${free} GiB free); PREFLIGHT_ONLY: nothing created or started"; exit 0; }
[ -f "$AUTH" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$AUTH')).get('production_launch_authorized') is True else 1)" || { echo "refused: no production authorisation at $AUTH" >&2; exit 2; }
mkdir -p $OUT; exec 7>"$OUT/.lane_$LANE.owner"; flock -n 7 || { echo "another owner runs lane $LANE" >&2; exit 2; }
cd $R && OUT=$OUT GEN=$GEN exec bash scripts/biel_field_jf/_run_jf.sh $LANE
