#!/usr/bin/env python
"""Render completed, descriptive atom/capture comparisons without new inference."""
from pathlib import Path
import hashlib
import html
import json
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'
OUT = ROOT / 'within_capture_pilot'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    return 'unsupported' if pd.isna(value) else f'{value:+.3f}'


def table(rows):
    body = []
    for r in rows.itertuples():
        body.append('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in [
            r.atom, r.altitude_label + ' m', number(r.within_standardized_association),
            number(r.between_standardized_association), r.band_transition_sequences,
            r.joint_transition_and_atom_variation_sequences,
        ]) + '</tr>')
    return ('<div class="scroll"><table><thead><tr><th>Atom</th><th>Altitude band</th>'
            '<th>Within journey</th><th>Between journeys</th><th>Journeys crossing band</th>'
            '<th>Crossing band + changing atom</th></tr></thead><tbody>' + ''.join(body) +
            '</tbody></table></div>')


def main():
    complete = json.loads((OUT / 'complete.json').read_text())
    for item in complete['outputs']:
        assert digest(item['path']) == item['sha256'], item['path']
    summary = json.loads((OUT / 'summary.json').read_text())
    protocol = json.loads((OUT / 'protocol.json').read_text())
    data = pd.read_parquet(OUT / 'associations.parquet')
    assert len(data) == 320 and not data.duplicated(['stratum', 'atom', 'altitude_band']).any()
    all_support = summary['support_by_stratum'][0]
    # These comparisons come from the previously inspected geographic hypotheses,
    # not the strongest observed pilot effects. All bands follow below.
    comparisons = [(1314, 1), (2615, 0), (2985, 1), (3077, 7), (3496, 7)]
    chosen = pd.concat([data[(data.stratum == 'ALL') & (data.atom == a) &
                            (data.altitude_band == b)] for a, b in comparisons])
    parts = ['''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Atoms, geography and journeys: bounded diagnostic</title>
<style>body{font:16px/1.55 system-ui;color:#203132;background:#f7f8f5;max-width:1150px;
margin:32px auto;padding:0 24px}h1{line-height:1.15;max-width:850px}.note{background:#e4ece7;
padding:18px 22px;border-left:4px solid #718c7c}.muted{color:#5b6968}table{border-collapse:collapse;
width:100%;font-size:14px}th,td{padding:10px;text-align:left;border-bottom:1px solid #d0d9d5}
th{font-weight:600}details{margin:16px 0;background:white;padding:15px;border:1px solid #d0d9d5}
summary{cursor:pointer;font-weight:600}.scroll{overflow:auto}a{color:#22654e}</style></head><body>
<h1>Do atom–altitude relationships appear within journeys?</h1>
<p>A completed diagnostic using eight selected atoms and existing continuous frame maxima.
This is a caption-selected native Mapillary sample, not national validation.</p>
<div class="note"><strong>This pilot does not separate landscape from apparatus.</strong>
The familiar altitude associations are stronger between journeys than within them. Genuine
landscape differences also occur between journeys, and most sampled journeys do not cross
altitude bands. A weak within-journey result is therefore not a reason to reject an atom.</div>''']
    parts.append(f'<p><strong>{all_support["compared_images"]:,} photographs · '
                 f'{all_support["compared_sequences"]:,} sequences · '
                 f'{all_support["compared_creators"]:,} contributors.</strong> '
                 f'{all_support["sequences_with_altitude_transition"]:,} sequences cross an altitude band; '
                 f'{all_support["sequences_without_altitude_transition"]:,} do not. '
                 f'{all_support["singleton_sequences"]:,} singleton sequences cannot enter this comparison.</p>')
    parts.append('''<p>Each sequence receives equal weight; each photograph within a sequence receives
equal weight. The numbers below are standardized covariance associations with a band-versus-rest
indicator. They are neither explained-variance fractions nor landscape probabilities. Their
different within/between denominators prevent interpreting their ratio as a causal fraction.</p>
<h2>Previously observed geographic relationships</h2>
<p>These rows follow the earlier geographic examples; they were not selected by the largest
pilot effect. All eight atoms, bands and seasons remain accessible below.</p>''')
    parts.append(table(chosen))
    parts.append('''<p><a href="../localization_geography/index.html">See the twelve localized photographs
and their historical geographic evidence</a>. Those historical fields have a separately documented
decode-validity qualification; this pilot has no decode-failure rows.</p>
<h2>Interpretation and next comparison</h2>
<p>Geographic replication across different acquisitions within seasons remains the positive
test. Localized photographs establish what the responses appear to depict. Within-journey
contrasts challenge acquisition explanations where the journey samples enough changing terrain.
Geodata describes the camera setting; it never supplies a photograph or pixel label.</p>
<p>Seasonal responses may differ. The supplementary support audit found all 20 active images
for atom 13760 came from one contributor. Removing that contributor makes its association
undefined; a range over the remaining supported omissions cannot establish transfer.
Rare apparatus controls have little support, and atom 2148’s
older association was with a biogeographic region, which this altitude-only pilot does not test.
No atom or image receives a landscape/confound label here.</p>
<h2>All comparisons</h2>''')
    for atom in protocol['atoms']:
        parts.append(f'<details><summary>Atom {atom}: all bands and seasons</summary>')
        for stratum in ['ALL', 'DJF', 'MAM', 'JJA', 'SON']:
            parts.append(f'<h3>{stratum}</h3>')
            parts.append(table(data[(data.atom == atom) & (data.stratum == stratum)]))
        parts.append('</details>')
    parts.append('''<p class="muted">The saved tables also contain raw covariances, slopes, variance
denominators, support and leave-one-contributor-out ranges. Those ranges are sensitivity checks,
not confidence intervals. Nearby photographs remain dependent; there are no new significance tests.</p>
<p><a href="protocol.json">Frozen protocol</a> · <a href="summary.json">Accounting and qualifications</a> ·
<a href="certificate.json">13 numerical checks</a> ·
<a href="associations.parquet">All numerical results</a> ·
<a href="support_audit.json">Contributor support audit</a></p></body></html>''')
    target = OUT / 'index.html'
    target.write_text(''.join(parts))
    receipt = {'script_sha256': digest(__file__), 'completed_run_sha256': digest(OUT / 'complete.json'),
               'support_audit_sha256': digest(OUT / 'support_audit.json'),
               'page_sha256': digest(target), 'numerical_rows': len(data),
               'scope': 'Read-only rendering; no new fits or tests.'}
    (OUT / 'report_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(target)


if __name__ == '__main__':
    main()
