#!/usr/bin/env python
"""Read-only full-dictionary geographic evidence browser, without semantic labels."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from replicate_atom_geography import identity, atomic_json, verify_products, ROOT, REPO

OUT=ROOT/'all_atom_support'
REVIEW=REPO/'graph_pipeline/outputs_v2_7b/global_atom_landscape_20260923/review'


def main():
    receipt=verify_products(OUT/'complete.json')
    assert receipt['comparisons']==8 and receipt['records']==262144
    for item in receipt['inputs']:assert identity(item['path'])==item
    columns=['atom','agreement','endpoint_active_both','endpoint_cells','top_cell_incident_share','G','top_cell_id']
    data={}
    for item in receipt['outputs']:
        p=Path(item['path']);d=pd.read_parquet(p).sort_values('atom')
        assert np.array_equal(d.atom,np.arange(32768))
        # Only display rounding; full precision remains in the linked Parquet products.
        rows=[]
        for a,r,active,cells,share,g,cell in d[columns].itertuples(index=False,name=None):
            rows.append([int(a),None if pd.isna(r) else round(r,6),int(active),int(cells),
                None if pd.isna(share) else round(share,6),float(g),None if pd.isna(cell) else str(int(cell))])
        data[p.stem]=rows
    photos_ready=(REVIEW/'complete.json').exists()
    relative=os.path.relpath(REVIEW/'pages',OUT)
    page=r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Geographic support across all atoms</title><style>
body{font:16px/1.5 system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#19363d;background:#f5f7f5}h1{font-size:32px}a{color:#155e75}.note{background:#e1ede9;padding:18px}select,input,button{font:inherit;padding:8px;margin:3px}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid #d4dddd;text-align:right}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}small{font-size:12px}label{display:inline-block;margin:5px}</style></head><body>
<h1>Geographic support across all 32,768 atoms</h1>
<p>Four seasons, two contributor-support conditions, fixed contrasts at 1–5 km. Every atom is included. The fields cover 7,245,622 eligible physical Mapillary photographs.</p>
<p class="note">Agreement measures repeated geographic contrasts, not landscape meaning. The strongest-cell share reveals whether a score is dominated by one hotspot. Small, generic or seasonal features remain eligible even when geographic agreement is weak or unsupported.</p>
<p><a href="../index.html">Illustrated findings and all three distance scales</a> · <a href="../../caption_evidence/index.html">Existing caption evidence</a> · <a href="complete.json">Input identities and full-precision tables</a></p>
<label>Season <select id="season"><option value="0">Winter (DJF)</option><option value="1">Spring (MAM)</option><option value="2" selected>Summer (JJA)</option><option value="3">Autumn (SON)</option></select></label>
<label>Contributors in each half <select id="creators"><option value="1">At least one</option><option value="3">At least three</option></select></label>
<label>Atom <input id="atom" type="number" min="0" max="32767" placeholder="All atoms"></label>
<label>Order <select id="sort"><option value="atom">Atom number</option><option value="agreement">Agreement: highest first</option><option value="negative">Agreement: lowest first</option><option value="activity">Active in both halves</option><option value="concentration">Strongest-cell share: highest first</option></select></label>
<p id="count"></p><div class="scroll"><table><thead><tr><th>Atom</th><th>Agreement</th><th>Active in both / compared cells</th><th>Strongest cell: mass touched</th><th>Signed G</th></tr></thead><tbody id="rows"></tbody></table></div>
<p><button id="prev">Previous</button><button id="next">Next</button></p>
<p><small>Active means a positive stored atom response, not verified presence of an object. Unsupported values are explicit. Contributor conditions change the geographic footprint and neighbor design. Incident mass is the sum of absolute weighted cross-products on every contrast touching a cell; shares sum to two over cells. G has squared atom-activation units and is sensitive to coordinate scaling. No p-values, semantic admissions, native-variance fractions or image masks are implied.</small></p>
<script>const data=PAYLOAD,photoBase=PHOTOBASE,photosReady=PHOTOSREADY;let page=0;const byId=id=>document.getElementById(id);const val=(x,n=3)=>x===null?'undefined':x.toFixed(n);
function draw(){const key=`s${byId('season').value}-c${byId('creators').value}-b0`,a=byId('atom').value,sort=byId('sort').value;let x=data[key].filter(r=>a===''||r[0]===Number(a));
function measure(r){return sort==='agreement'?r[1]:sort==='negative'?(r[1]===null?null:-r[1]):sort==='activity'?r[2]:r[4]}
x.sort((u,v)=>{if(sort==='atom')return u[0]-v[0];let a=measure(u),b=measure(v);return a===null?(b===null?u[0]-v[0]:1):b===null?-1:b-a||u[0]-v[0]});let pages=Math.max(1,Math.ceil(x.length/75));page=Math.max(0,Math.min(page,pages-1));byId('count').textContent=`${x.length.toLocaleString()} atoms · page ${page+1} of ${pages}`;
byId('rows').innerHTML=x.slice(page*75,page*75+75).map(r=>`<tr><td>${photosReady?`<a href="${photoBase}/${String(Math.floor(r[0]/64)).padStart(4,'0')}.html#a${r[0]}">${r[0]}</a>`:r[0]}</td><td>${val(r[1])}</td><td>${r[2].toLocaleString()} / ${r[3].toLocaleString()}</td><td title="Cell ${r[6]===null?'unsupported':r[6]}">${r[4]===null?'undefined':(100*r[4]).toFixed(2)+'%'}</td><td>${r[5].toExponential(3)}</td></tr>`).join('');byId('prev').disabled=page===0;byId('next').disabled=page===pages-1}
for(let id of ['season','creators','atom','sort'])byId(id).oninput=()=>{page=0;draw()};byId('prev').onclick=()=>{page--;draw()};byId('next').onclick=()=>{page++;draw()};draw();</script></body></html>'''
    page=page.replace('PAYLOAD',json.dumps(data,separators=(',',':'),allow_nan=False)).replace('PHOTOBASE',json.dumps(relative)).replace('PHOTOSREADY',str(photos_ready).lower())
    target=OUT/'index.html';tmp=target.with_suffix('.tmp.html');tmp.write_text(page);tmp.replace(target)
    atomic_json(OUT/'html.complete.json',dict(inputs=[identity(__file__),identity(OUT/'complete.json')],outputs=[identity(target)],atoms=32768,comparisons=8,photographic_links_enabled=photos_ready))
    print(json.dumps(dict(page=str(target),bytes=target.stat().st_size,atoms=32768,comparisons=8)))


if __name__=='__main__':main()
