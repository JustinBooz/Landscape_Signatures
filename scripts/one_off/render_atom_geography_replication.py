#!/usr/bin/env python
"""Render completed geographic comparisons, retaining explicit incomplete scope.

This is a read-only descriptive consumer. It does not classify atoms or images.
"""
from pathlib import Path
import argparse
import hashlib
import html
import json
import os

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'
GEO = ROOT / 'geographic_replication'
ATOMS = [1314, 2615, 2985, 3077, 2148, 3496, 13760, 31096]
SEASONS = ['DJF', 'MAM', 'JJA', 'SON']
BANDS = ['1–5 km', '5–20 km', '20–80 km']


def identity(p):
    p = Path(p)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest())


def number(x, signed=False):
    return 'undefined' if x is None or not np.isfinite(x) else format(x, '+.3f' if signed else '.3g')


def render():
    e = html.escape
    records, inputs, selected = [], [], []
    pair_receipt = GEO / 'pairs/complete.json'
    pair_record = json.loads(pair_receipt.read_text())
    from replicate_atom_geography import generation_key, SPEC
    assert pair_record['key'] == generation_key(REPO / 'scripts/one_off/replicate_atom_geography.py', SPEC, GEO / 'metadata/complete.json')
    meta_receipt = GEO / 'metadata/complete.json'
    for p in [pair_receipt, meta_receipt]:
        inputs.append(identity(p))
    for s, season in enumerate(SEASONS):
        fr = GEO / 'fields' / f'{season}.complete.json'
        if not fr.exists():
            continue
        field = json.loads(fr.read_text())
        assert field['metadata_receipt'] == identity(meta_receipt)
        # The production scorer pins these same four generations in this order.
        key = generation_key(REPO / 'scripts/one_off/replicate_atom_geography.py', SPEC, pair_receipt, fr)
        inputs.append(identity(fr))
        for c in (1, 2, 3):
            for b, band in enumerate(BANDS):
                tag = f's{s}-c{c}-b{b}'
                rp = GEO / 'scores' / f'{tag}.complete.json'
                if not rp.exists():
                    continue
                r = json.loads(rp.read_text())
                assert r['key'] == key, f'Stale score: {tag}'
                assert len(r['outputs']) == 1
                oi = r['outputs'][0]
                actual = identity(oi['path'])
                assert actual['sha256'] == oi['sha256'] and actual['bytes'] == oi['bytes']
                d = pd.read_parquet(oi['path']).sort_values('atom')
                assert np.array_equal(d.atom.to_numpy(), np.arange(32768))
                assert d.season.eq(season).all() and d.minimum_creators_each_half.eq(c).all()
                finite = d.agreement.dropna()
                rec = dict(tag=tag, season=season, band=band, creators=c, defined=len(finite),
                    positive=int((finite > 0).sum()), median=float(finite.median()),
                    q10=float(finite.quantile(.1)), q90=float(finite.quantile(.9)),
                    centers=int(d.represented_centers.iloc[0]), pairs=int(d.directed_pairs.iloc[0]))
                records.append(rec)
                inputs += [identity(rp), actual]
                for row in d[d.atom.isin(ATOMS)].to_dict('records'):
                    selected.append(dict(tag=tag, **row))
    support = []
    audit_receipt = GEO / 'panel_support_audit/complete.json'
    if audit_receipt.exists():
        audit = json.loads(audit_receipt.read_text())
        for oi in audit['inputs'] + audit['outputs']:
            actual = identity(oi['path'])
            assert actual['sha256'] == oi['sha256'] and actual['bytes'] == oi['bytes']
        inputs.append(identity(audit_receipt))
        audit_path = GEO / 'panel_support_audit/summary.json'
        inputs.append(identity(audit_path))
        support = json.loads(audit_path.read_text())['atoms']
        assert len(support) == 64
        assert {(r['atom'],r['season'],r['minimum_creators_each_half']) for r in support} == {
            (a,s,c) for a in ATOMS for s in SEASONS for c in (1,3)}
    def link(p, label):
        return f'<a href="{e(os.path.relpath(p, GEO))}">{e(label)}</a>'
    chunks = ['''<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Atom geographic replication</title>
<style>body{font:16px system-ui;line-height:1.5;max-width:1180px;margin:36px auto;padding:0 22px;color:#173039;background:#f5f7f5}h1{font-size:30px}section{background:white;padding:22px;margin:22px 0;border:1px solid #d4dddd;border-radius:8px}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%}td,th{padding:7px;text-align:right;border-bottom:1px solid #dde3e2}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}.note{padding:18px;background:#e5eeea}a{color:#145f75}summary{cursor:pointer}</style></head><body>
<h1>Do atom responses repeat geographically across captures?</h1>
<p>This analysis compares independent contributor groups within each season. Its agreement score describes repeated geographic contrasts in visual responses. It is not a probability that an atom depicts landscape.</p>''']
    chunks.append(f'<p class="note"><strong>{len(records)} / 36 comparisons complete.</strong> Every completed comparison includes all 32,768 atoms. The geographic replication population contains 7,245,622 eligible physical Mapillary images; the underlying response cache covers the full 16,576,564-row corpus. Missing comparisons are unfinished, not negative results.</p>')
    links = [(ROOT / 'local_perturbation/index.html', 'Twelve-photo mechanism check'),
        (GEO / 'maps/index.html', 'Seasonal maps for the eight review atoms'),
        (GEO / 'all_atom_support/index.html', 'Support and concentration for all 32,768 atoms'),
        (GEO / 'panel_support_audit/report.md', 'Support and hotspot audit'),
        (ROOT / 'localization_geography/index.html', 'Photographs and historical biogeography'),
        (ROOT / 'caption_evidence/index.html', 'Existing caption evidence'),
        (REPO / 'v2/atom_geographic_replication_prereg.md', 'Frozen analysis specification')]
    chunks.append('<p>' + ' · '.join(link(p,label) for p,label in links if p.exists()) + '</p>')
    chunks.append('''<section><h2>What the comparison measures</h2><p>Each field first averages photographs within actual acquisitions and then gives acquisitions equal weight within a place and season. Whole contributors belong to separate halves. Positive agreement means that a place-to-place change in one half tends to repeat in the other. Seasons remain separate; winter and summer may legitimately differ.</p><p>The score ranges from −1 to +1 when defined. It weights a fixed metadata-only design of nearby places, using distance bands of 1–5, 5–20 and 20–80 km. It does not measure explained native embedding variance. Geographic patterns of equipment can also produce positive agreement.</p><p>The one-, two- and three-contributor conditions describe different supported geographic subsets. A change between them can reflect changed coverage as well as capture support. Undefined values and missing support do not disqualify an atom.</p></section>
''')
    if support:
        chunks.append('''<section><h2>What the support audit establishes</h2><p>At 1–5 km with at least one contributor per half, street-associated atom 2615 repeats across seasons (agreement 0.734–0.780), as does tree/forest-associated atom 3496 (0.358–0.416). Their activity overlaps across thousands of cells. The strongest single cell touches only 1.03–2.09% and 0.64–1.64%, respectively, of the absolute contrast-product mass in a season. Caption associations and localized photographs support these interpretations; the terms are context, not validated names for every occurrence.</p><p>For snow/glacier-associated atom 3077, summer agreement 0.963 is dominated by one cell touching <strong>98.98%</strong> of that mass. Only 130 of 12,281 comparison cells are active in both halves. This may be meaningful localized evidence, but it does not establish broad replication.</p><p>Dashboard-associated atom 2148 reaches agreement 0.506 in the winter ≥3-contributor subset. Its strongest cell touches 25.22% of the mass. This counterexample remains evidence that geography alone cannot determine landscape meaning.</p><p>The agreement statistic is a weighted cosine of geographic contrasts, not a Pearson correlation of cell values. The audit retains signed G, energies, active and observed-zero support, and concentration. A cell touches a contrast when it is either endpoint; incident shares sum to two across all cells, and are not a probability distribution.</p></section>''')
    chunks.append('''<section><h2>All-atom descriptive distribution</h2><p>These are dictionary summaries, not counts of validated landscape atoms. Positive agreement alone carries no significance claim.</p><div class="scroll"><table><tr><th>Season / distance / contributors per half</th><th>Centers</th><th>Defined atoms</th><th>Positive</th><th>10th percentile</th><th>Median</th><th>90th percentile</th></tr>''')
    for r in records:
        chunks.append(f'<tr><td>{r["season"]} / {r["band"]} / ≥{r["creators"]}</td><td>{r["centers"]:,}</td><td>{r["defined"]:,}</td><td>{r["positive"]:,}</td><td>{number(r["q10"],True)}</td><td>{number(r["median"],True)}</td><td>{number(r["q90"],True)}</td></tr>')
    chunks.append('</table></div></section>')
    for atom in ATOMS:
        chunks.append(f'<section id="atom-{atom}"><h2>Atom {atom}</h2><p>Fixed prior review panel; selected before this geographic replication result. '+link(ROOT / 'localization_geography/index.html', 'Photographic and historical context')+'</p><div class="scroll"><table><tr><th>Season / distance</th><th>≥1 contributor / half</th><th>≥2</th><th>≥3</th></tr>')
        chosen = [r for r in selected if r['atom'] == atom]
        for s, season in enumerate(SEASONS):
            for b, band in enumerate(BANDS):
                row = f'<tr><td>{season} / {band}</td>'
                for c in (1, 2, 3):
                    found = [r for r in chosen if r['tag'] == f's{s}-c{c}-b{b}']
                    row += '<td>'+ (number(found[0]['agreement'], True) if found else 'pending')+'</td>'
                chunks.append(row+'</tr>')
        chunks.append('</table></div>')
        atom_support = [r for r in support if r['atom'] == atom]
        if atom_support:
            chunks.append('<h3>Support and concentration at 1–5 km</h3><div class="scroll"><table><tr><th>Season / contributors per half</th><th>Active in both / compared cells</th><th>Strongest cell: mass touched</th><th>Signed G</th><th>Energy A</th><th>Energy B</th></tr>')
            for r in atom_support:
                es = r['endpoint_support']
                top = r['top_incident_cells']
                share = f'{100*top[0]["incident_absolute_mass_share"]:.2f}%' if top else 'undefined'
                chunks.append(f'<tr><td>{r["season"]} / ≥{r["minimum_creators_each_half"]}</td><td>{es["active_both"]:,} / {es["cells"]:,}</td><td>{share}</td><td>{number(r["G"])}</td><td>{number(r["energy_A"])}</td><td>{number(r["energy_B"])}</td></tr>')
            chunks.append('</table></div><p>Activity means a strictly positive stored response; zero response is not proof that the feature is absent. G and energies use squared atom-activation units, so magnitudes across atoms depend on dictionary scaling.</p>')
        map_path = GEO / 'maps' / f'atom-{atom}.png'
        if map_path.exists():
            chunks.append(f'<p>{link(map_path,"Seasonal response map")}</p><img loading="lazy" style="width:100%;height:auto" src="{e(os.path.relpath(map_path,GEO))}" alt="Seasonal mean responses for atom {atom}">')
        chunks.append('<details><summary>Signed cross-product and energies at every scale</summary><p>Very small energies can yield a large normalized agreement, so normalized scores alone must not determine practical importance.</p><div class="scroll"><table><tr><th>Season / band / contributors</th><th>Signed G</th><th>Energy A</th><th>Energy B</th></tr>')
        for r in chosen:
            b = int(r['tag'].rsplit('b', 1)[1])
            chunks.append(f'<tr><td>{r["season"]} / {BANDS[b]} / ≥{r["minimum_creators_each_half"]}</td><td>{number(r["G"])}</td><td>{number(r["energy_A"])}</td><td>{number(r["energy_B"])}</td></tr>')
        chunks.append('</table></div></details></section>')
    chunks.append('<p>'+link(GEO/'report_summary.json', 'All report data and input hashes')+'</p></body></html>')
    result = dict(completed_comparisons=len(records), expected_comparisons=36,
        status='complete' if len(records)==36 else 'partial', all_atom_distributions=records,
        fixed_panel_records=selected, fixed_panel_support=support, inputs=inputs, renderer=identity(__file__),
        interpretation='Descriptive geographic replication, not semantic classification or significance.')
    # JSON roundtrip converts IEEE NaN to explicit null for absent standardized effects.
    def clean(x):
        if isinstance(x, dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x, list): return [clean(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x): return None
        return x
    for p, content in [(GEO/'report_summary.json', json.dumps(clean(result), indent=2, allow_nan=False)),
                       (GEO/'index.html', ''.join(chunks))]:
        tmp = p.with_suffix(p.suffix+'.tmp'); tmp.write_text(content); tmp.replace(p)
    print(json.dumps(dict(comparisons=len(records), page=str(GEO/'index.html'))))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    render()
