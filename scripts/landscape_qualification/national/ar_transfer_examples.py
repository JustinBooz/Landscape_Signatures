#!/usr/bin/env python3
"""Create inspectable original-crop examples; no model inference or image edits."""
from pathlib import Path
import base64
import hashlib
import html
import json

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
OLD = ROOT.parent / 'step9_decisive_expansion_20261230'


def main():
    result_path = ROOT / 'analysis/results.json'
    data = json.loads(result_path.read_text())
    cohort = json.loads((OLD / 'cohort_v1/analysis.json').read_text())
    index = json.loads((ROOT / 'extractor/output_index.json').read_text())
    endpoint = 'attention_conditional_L12'
    # Illustrations are selected mechanically, never used to change eligibility.
    area = [r for r in data['analyses']['all']['area_rows']
            if r['stratum'] == 'primary' and r['arm'] == 'cross_provider'
            and r['layout_pair'] == 'layout_expectation' and r['endpoint'] == endpoint
            and r['score'] is not None]
    area.sort(key=lambda r: (r['score'], r['area_id']))
    chosen = [area[0], area[-1]]
    quartets = {q['quartet_id']: q for q in cohort['quartets']}
    units = {}
    for u in index['units']:
        if u['layout'] == 'A':
            units.setdefault(u['capture_key'], []).append(u)
    pieces = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Attention transfer: photographed examples</title>
<style>body{font:16px/1.5 system-ui;margin:32px;color:#243044;background:#f8fafc}
h1,h2{max-width:1000px}p{max-width:1100px}section{margin:50px 0}.row{display:grid;grid-template-columns:repeat(8,minmax(90px,1fr));gap:5px}
img{width:100%;display:block}figure{margin:0}figcaption{font-size:11px;color:#586579}.card{padding:15px;background:white;margin:18px 0;border:1px solid #dce3eb}
code{overflow-wrap:anywhere}a{color:#126777}</style>
<h1>Attention transfer: photographs behind two contrasting areas</h1>
<p>These are the unchanged retained crop pixels. Each row is an eight-view tour from one panorama: the 0° four-view ring followed by the 45° ring. <b>Columns do not align geographic headings across captures.</b> The origin is arbitrary; the statistical attention comparison does not rely on heading metadata.</p>
<p>Illustrative selection: the lowest and highest area-level layer-12 attention repeat score, then the median supported quartet score within each selected area. Selection does not alter any estimate or eligibility decision. These two examples cannot establish the cause of a result or represent Switzerland.</p>''']
    evidence = []
    read_bytes = 0
    for ar in chosen:
        rows = [r for r in data['analyses']['all']['quartet_rows']
                if r['stratum'] == 'primary' and r['arm'] == 'cross_provider'
                and r['layout_pair'] == 'layout_expectation' and r['endpoint'] == endpoint
                and r['area_id'] == ar['area_id'] and r['D'] > 0]
        rows.sort(key=lambda r: (r['C']/r['D'], r['quartet_id']))
        row = rows[len(rows)//2]
        q = quartets[row['quartet_id']]
        pieces += [f'<section><h2>{html.escape(ar["area_id"])}: area C/D {ar["score"]:.3f}</h2>',
                   f'<p>Illustrative quartet <code>{q["quartet_id"]}</code>; quartet C/D {row["C"]/row["D"]:.3f}. Scores describe repeatable differentiation, not variance explained or semantic meaning.</p>']
        files = []
        for role, label in [('ep','Place P, observation 1'), ('eq','Place Q, observation 1'),
                            ('lp','Place P, observation 2'), ('lq','Place Q, observation 2')]:
            key = q[role]
            us = sorted(units[key], key=lambda u:u['phase_deg'])
            pieces.append(f'<div class="card"><h3>{label} · {html.escape(us[0]["provider"])}</h3><p><code>{html.escape(key)}</code></p><div class="row">')
            for u in us:
                for face in sorted(u['faces'], key=lambda f:f['slot']):
                    p = Path(face['path']);raw = p.read_bytes();read_bytes += len(raw)
                    assert hashlib.sha256(raw).hexdigest() == face['sha256']
                    uri = 'data:image/png;base64,' + base64.b64encode(raw).decode()
                    pieces.append(f'<figure><img alt="{html.escape(label)}; local render angle {face["yaw_deg"]} degrees" src="{uri}"><figcaption>Render angle {face["yaw_deg"]}°</figcaption></figure>')
                    files.append({'path':str(p),'sha256':face['sha256']})
            pieces.append('</div></div>')
        pieces.append('</section>')
        evidence.append({'area_id':ar['area_id'],'quartet_id':q['quartet_id'],
                         'area_score':ar['score'],'quartet_score':row['C']/row['D'], 'source_files':files})
    pieces.append('<p>All four source panoramas remain distinct. Dates, offsets, complete layout-B measurements, exclusions and geographic support are retained in the experiment’s cohort and analysis receipts.</p></html>')
    output = ROOT / 'photographic_examples.html'
    output.write_text('\n'.join(pieces))
    (ROOT / 'photographic_examples_receipt.json').write_text(json.dumps({
        'schema':'ar_transfer_photographic_examples/1','source':str(Path(__file__).resolve()),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'analysis_sha256':hashlib.sha256(result_path.read_bytes()).hexdigest(),
        'selection':'lowest/highest L12 area score, then median quartet score; illustrative only',
        'source_png_bytes_read':read_bytes,'html_bytes':output.stat().st_size,
        'html_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'examples':evidence,
    },indent=2)+'\n')
    print(output)


if __name__ == '__main__':
    main()
