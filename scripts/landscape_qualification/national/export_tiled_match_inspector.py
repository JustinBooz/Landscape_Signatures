"""Export inspectable, saved national-A audit matches without vector reads."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import national_a_tiled_retrieval as retrieval


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>National landscape analogue audit</title>
<style>body{font:16px system-ui;margin:28px auto;max-width:1200px;padding:0 20px;color:#20352d;background:#f5f5ee}h1{font-size:28px}p{max-width:1000px;line-height:1.5}select{padding:8px;margin:4px}main{display:grid;grid-template-columns:1fr 1fr;gap:24px}article{background:white;padding:16px;border:1px solid #d3d9ce}svg{width:100%;height:auto;background:#fafbf8}table{width:100%;font-size:13px;border-collapse:collapse}td,th{text-align:left;padding:5px;border-bottom:1px solid #eee}small{display:block;color:#51685a}a{color:#175f49}@media(max-width:800px){main{grid-template-columns:1fr}}</style>
<h1>Distant local and pedestrian-context analogues</h1>
<p>These saved matches compare all 2,112 October-model coordinates against the complete eligible national reference pool. Local scores describe the queried panorama; context scores average observed neighbours within 500 m walking distance. Context includes same-group captures and is descriptive. Partners are at least 100 km away and belong to another recorded group. Similar scores do not establish shared human experience or contiguous signature regions.</p>
<p>This is the fixed engineering audit panel, not a countrywide comparison catalogue. The faint map points are 5 km display cells containing recorded panoramas; they are not signature regions. Lines connect comparisons, not walking routes. <a href="http://127.0.0.1:8766/">Open the national context map</a> for exact capture lookup and support.</p>
<label>Query <select id="query"></select></label>
<label>Target provider <select id="provider"><option>Google</option><option>Mapillary</option><option>Apple</option></select></label>
<label>List <select id="kind"><option value="diversity">Distinct groups / 1 km cells</option><option value="raw">Raw nearest eight</option></select></label>
<label>Search <select id="method"><option value="approx">Candidate method</option><option value="exact">Exact reference</option></select></label>
<p id="detail"></p><main><article id="local"></article><article id="context500"></article></main>
<script>const D=__DATA__;
const query=document.getElementById('query');
for(const p of ['fresh','old','zero'])for(const id of D.panels[p+'_ids']){let o=document.createElement('option');o.value=id;o.textContent=`${id} · ${p} · source ${D.points[id].s}`;query.append(o)}
const f=x=>Number(x).toPrecision(10), esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function map(q,ids){const [e0,e1,n0,n1]=D.extent,W=540,H=350;const x=e=>20+(e-e0)/(e1-e0)*(W-40),y=n=>H-20-(n-n0)/(n1-n0)*(H-40);let z=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="LV95 positions of query and distant matches">`;for(const p of D.background)z+=`<circle cx="${x(p[0])}" cy="${y(p[1])}" r="1" fill="#dce3da"/>`;const a=D.points[q];for(let i=0;i<ids.length;i++){let b=D.points[ids[i]];z+=`<line x1="${x(a.e)}" y1="${y(a.n)}" x2="${x(b.e)}" y2="${y(b.n)}" stroke="#c4d1c4"/><circle cx="${x(b.e)}" cy="${y(b.n)}" r="4" fill="#287b6a"/><text x="${x(b.e)+5}" y="${y(b.n)-4}" font-size="10">${i+1}</text>`}return z+`<circle cx="${x(a.e)}" cy="${y(a.n)}" r="6" fill="#c85d35"/><text x="18" y="16" font-size="12">North ↑ · East → · query orange</text></svg>`}
function render(){let q=Number(query.value),pr=document.getElementById('provider').value,k=document.getElementById('kind').value,m=document.getElementById('method').value,p=D.points[q];document.getElementById('detail').textContent=`Query ${q}: LV95 ${f(p.e)}, ${f(p.n)}; ${p.d} context donors; source code ${p.s}.`;
for(const ch of ['local','context500']){let el=document.getElementById(ch),r=D.records[q+'|'+ch+'|'+pr],title=ch==='local'?'Original local scores':'500 m pedestrian context';if(!r){el.innerHTML=`<h2>${title}</h2><p>Context unavailable for this query; local comparisons remain available.</p>`;continue}let ids=r[m+'_'+k+'_ids'],dist=r[m+'_'+k+'_l2'];let rc=r[k+'_recall'];let t=`<h2>${title}</h2><small>Candidate-method recall against exact reference: ${rc===null?'unavailable':(100*rc).toFixed(2)+'%'}; eligible references: ${r.reference_eligible.toLocaleString()}.</small>`+map(q,ids)+`<table><tr><th>Rank / capture</th><th>L2 distance</th><th>500 m donors / LV95</th></tr>`;for(let i=0;i<ids.length;i++){let b=D.points[ids[i]];t+=`<tr><td>${i+1}. ${esc(ids[i])}</td><td>${f(dist[i])}</td><td>${b.d}<small>${f(b.e)}, ${f(b.n)}</small></td></tr>`}el.innerHTML=t+'</table>';}}
for(const id of ['query','provider','kind','method'])document.getElementById(id).onchange=render;render();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--tiled', type=Path, required=True)
    args = parser.parse_args()
    data = retrieval.Data(args.root, vectors=False)
    audit_path, panel_path = args.tiled/'audit.json', args.tiled/'panels.json'
    audit, panels = json.loads(audit_path.read_text()), json.loads(panel_path.read_text())
    assert audit['binding_sha256'] == data.binding_sha
    assert audit['panel_sha256'] == hashlib.sha256(panel_path.read_bytes()).hexdigest()
    ids = set()
    for record in audit['records']:
        ids.add(record['query_id'])
        for method in ('exact', 'approx'):
            for kind in ('raw', 'diversity'):
                ids.update(record[f'{method}_{kind}_ids'])
    ordered = np.asarray(sorted(ids), np.int64)
    rows = np.searchsorted(data.ids, ordered)
    assert np.array_equal(data.ids[rows], ordered)
    points = {int(cid): {'e': float(data.meta['capture_e'][r]),
                        'n': float(data.meta['capture_n'][r]),
                        's': int(data.meta['source_code'][r]), 'd': int(data.donors[r])}
              for cid, r in zip(ordered, rows)}
    out = args.tiled/'inspection'; out.mkdir(exist_ok=True)
    header = ['panel','query_id','query_source','query_support','channel','target_family',
              'method','list','rank','match_id','l2','query_e','query_n','match_e','match_n',
              'query_500m_donors','match_500m_donors']
    count = 0
    with (out/'matches.csv.tmp').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(header)
        for r in audit['records']:
            q = points[r['query_id']]
            for method in ('exact','approx'):
                for kind in ('raw','diversity'):
                    for rank,(cid,distance) in enumerate(zip(r[f'{method}_{kind}_ids'],r[f'{method}_{kind}_l2']),1):
                        p = points[cid]
                        writer.writerow([r[x] for x in header[:6]] + [method,kind,rank,cid,distance,
                            q['e'],q['n'],p['e'],p['n'],q['d'],p['d']]); count += 1
    os.replace(out/'matches.csv.tmp',out/'matches.csv')
    cells = np.unique(np.column_stack([np.floor(data.meta[x]/5000).astype(int)
                                      for x in ('capture_e','capture_n')]),axis=0)
    records = {f"{r['query_id']}|{r['channel']}|{r['target_family']}":
               {k:v for k,v in r.items() if k in ('reference_eligible','raw_recall','diversity_recall')
                or k.startswith(('exact_','approx_'))} for r in audit['records']}
    payload = {'panels':panels,'records':records,'points':points,
               'background':((cells+.5)*5000).tolist(),
               'extent':[float(data.meta['capture_e'].min())-5000,float(data.meta['capture_e'].max())+5000,
                         float(data.meta['capture_n'].min())-5000,float(data.meta['capture_n'].max())+5000]}
    content = HTML.replace('__DATA__',json.dumps(payload,separators=(',',':')).replace('</','<\\/'))
    (out/'matches.html.tmp').write_text(content); os.replace(out/'matches.html.tmp',out/'matches.html')
    receipt = {'schema':'national_a_match_inspection/1','vector_payload_reads':False,
               'audit_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),
               'records':len(audit['records']),'csv_rows':count,'unique_capture_ids':len(points),
               'files':{name:{'bytes':(out/name).stat().st_size,'sha256':hashlib.sha256((out/name).read_bytes()).hexdigest()}
                        for name in ('matches.csv','matches.html')}}
    retrieval.old.atomic_json(out/'receipt.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
