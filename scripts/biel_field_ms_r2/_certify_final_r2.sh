#!/usr/bin/env bash
# Certification records on the FINAL code identity: F3 development (seeds 1000-1149) and certification (seeds 500000-500299), the interval
# certification table, the known-answer evidence and the real-row pair check. Deterministic: same seeds, same numbers.
set -eu
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; cd $R
$PY -u scripts/biel_field_ms_r2/f3_calibration_r2.py --phase development --n 150 --methods percentile,t_ratio,t_ratio_wide,hac_bartlett,hac_uniform | /usr/bin/grep "blocks [0-9]"
$PY -u scripts/biel_field_ms_r2/f3_calibration_r2.py --phase certification --n 300 --methods hac_uniform,percentile | /usr/bin/grep "blocks [0-9]"
$PY -u - <<'PY'
import json, hashlib
from pathlib import Path
G = Path('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2/certify'); c = json.load(open(G / 'f3_certification.json'))
tab = dict(method='hac_uniform', bins=c['bins']['hac_uniform'], rule=c['rule'], seeds=c['seeds'], source=str(G / 'f3_certification.json'), source_sha256=hashlib.sha256((G / 'f3_certification.json').read_bytes()).hexdigest(),
           development=dict(file=str(G / 'f3_development.json'), seeds=[1000, 1150], note='method chosen on development seeds only (highest coverage in every observable bin among t_ratio, hac_bartlett, hac_uniform; percentile and t_ratio_wide reported); certification seeds never used before'),
           reference_procedure=dict(method='percentile (the reviewed r2 procedure)', bins=c['bins']['percentile'], certified_bins=sum(b['certified'] for b in c['bins']['percentile'])), code=c['code'],
           labels='certified bins: interval emitted with the achieved synthetic coverage and its Wilson interval; all other bins: withheld (descriptive means kept)')
json.dump(tab, open(G / 'f3_interval_certification.json', 'w'), indent=1); print('table written; certified bins:', [(b['blocks_min'], b['range_over_side_min'], round(b['coverage'], 4)) for b in tab['bins'] if b['certified']])
PY
$PY -u scripts/biel_field_ms_r2/known_answer_evidence_r2.py > /dev/null && echo "known-answer evidence written"
$PY -u scripts/biel_field_ms_r2/check_pairs_r2.py
