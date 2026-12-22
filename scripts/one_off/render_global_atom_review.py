#!/usr/bin/env python
"""Full-dictionary photographic review inventory; no automatic semantic admission."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import html
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
import index_landscape_signal as I
import global_atom_landscape as G
sys.path.insert(0,str(I.REPO/'graph_pipeline'))
import corpus_tars
from s37c_region_crop_select import square518

OUT=G.ROOT/'review'


def identity():return I.digest([I.ident(__file__,True),I.ident(G.SPEC,True),I.ident(I.REPO/'graph_pipeline/s37c_region_crop_select.py',True),I.ident(Path(corpus_tars.__file__),True)])


def grid_for(ip,ix,v,norms,frame,atom):
    a,b=ip[frame*64],ip[(frame+1)*64]
    rows=np.repeat(np.arange(64),np.diff(ip[frame*64:(frame+1)*64+1]))
    hit=(ix[a:b]==atom)&(v[a:b]>0)
    grid=np.bincount(rows[hit],weights=v[a:b][hit].astype(np.float32),minlength=64).astype(np.float32)
    nn=norms[frame*64:(frame+1)*64];grid[~(np.isfinite(nn)&(nn>0))]=0
    return grid


def choose(examples):
    records=[]
    for atom,group in examples.groupby('atom',sort=True):
        strong=group[group.arm=='strong'].sort_values(['activation','global_index'],ascending=[False,True],kind='stable').iloc[0]
        records.append(strong.to_dict())
        other=group[group.arm=='hash_sampled'].copy();other=other[other.global_index!=strong.global_index]
        diverse=other[other.source!=strong.source]
        if len(diverse):other=diverse
        if len(other):
            other['order_key']=other.sample_key_uint64.map(int)
            records.append(other.sort_values(['order_key','global_index']).iloc[0].drop(labels=['order_key']).to_dict())
    return pd.DataFrame(records)


def battery():
    ip=np.zeros(65,np.int64);ip[1:]=1;ix=np.array([2]);v=np.array([3.]);norms=np.ones(64)
    assert grid_for(ip,ix,v,norms,0,2)[0]==3
    ip=np.zeros(65,np.int64);ip[64]=1;assert grid_for(ip,ix,v,norms,0,2)[63]==3
    norms[63]=0;assert grid_for(ip,ix,v,norms,0,2).max()==0
    im=Image.new('RGB',(1036,518));im.paste((255,0,0),(0,0,259,518));im.paste((0,255,0),(259,0,777,518));im.paste((0,0,255),(777,0,1036,518));crop=square518(im)
    assert crop.size==(518,518) and crop.getpixel((0,0))==(0,255,0) and crop.getpixel((517,517))==(0,255,0)
    rows=pd.DataFrame([{'atom':0,'arm':'strong','source':'a','activation':3.,'global_index':0,'sample_key_uint64':None},
        {'atom':0,'arm':'hash_sampled','source':'a','activation':1.,'global_index':1,'sample_key_uint64':'1'},
        {'atom':0,'arm':'hash_sampled','source':'b','activation':1.,'global_index':2,'sample_key_uint64':'999'}])
    assert choose(rows).global_index.tolist()==[0,2]
    OUT.mkdir(parents=True,exist_ok=True);I.atomic_json(OUT/'certificate.json',{'key':identity(),'status':'PASS','checks':5});print('Render checks PASS 5',flush=True)


def prepare():
    base=json.loads((G.ROOT/'complete.json').read_text());assert I.check_receipt(G.ROOT/'complete.json',base['key'])
    rootkey=I.digest([identity(),I.ident(G.ROOT/'complete.json',True),I.ident(I.BASE/'canonical_tar_index.parquet',True)])
    done=OUT/'prepare.done.json'
    if I.check_receipt(done,rootkey):return rootkey,pd.read_parquet(OUT/'selected.parquet')
    examples=pd.read_parquet(G.ROOT/'examples.parquet');sel=choose(examples);wanted=np.unique(sel.global_index)
    rows=[]
    cols=['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type','source','stl_type','cell_id']
    for path in sorted((I.OUT/'metadata').glob('*.parquet')):
        d=pd.read_parquet(path,columns=cols);rows.append(d[d.global_index.isin(wanted)])
    meta=pd.concat(rows,ignore_index=True);assert meta.global_index.is_unique and len(meta)==len(wanted)
    sel=sel.merge(meta,on=['global_index','source'],validate='many_to_one',how='left');assert sel.image_uid.notna().all()
    valid=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r');assert valid[sel.global_index.to_numpy()].all()
    p=OUT/'selected.parquet';I.atomic_parquet(p,pa_table(sel));I.receipt(done,rootkey,[p]);return rootkey,sel


def pa_table(df):
    import pyarrow as pa
    return pa.Table.from_pandas(df,preserve_index=False)


def render_shard(task):
    stem,records,rootkey=task;done=OUT/'shards'/(stem+'.done.json');key=I.digest([rootkey,stem,records])
    if I.check_receipt(done,key):return json.loads(done.read_text())['counts']
    group=pd.DataFrame(records);gi=np.load(I.CODES/(stem+'.global_index.npy'))
    with np.load(I.CODES/(stem+'.codes.npz')) as z:ip=z['indptr'];ix=z['indices'];v=z['data']
    norms=np.load(I.CODES/(stem+'.norms.npy'));images=[];result=[]
    wants={corpus_tars.member_name(SimpleNamespace(**r)):int(r['global_index']) for r in group.drop_duplicates('global_index').to_dict('records')}
    by_g={int(g):gg for g,gg in group.groupby('global_index')}
    for r in group.itertuples():assert gi[r.row_index_in_file]==r.global_index
    tar,path,status=corpus_tars.open_tar(embedding_file=stem+'.pt')
    # Traverse once per tar and stop as soon as all selected members are seen.
    with tar:
        for member in tar:
            if member.name not in wants:continue
            g=wants.pop(member.name);gg=by_g[g];p=OUT/'images'/f'{g}.jpg'
            try:
                fh=tar.extractfile(member)
                with Image.open(fh) as im:base=square518(im.convert('RGB'));thumb=base.resize((384,384),Image.Resampling.LANCZOS)
                temp=p.with_suffix('.tmp.jpg');thumb.save(temp,quality=85);os.replace(temp,p);images.append(p)
                for r in gg.itertuples():
                    grid=grid_for(ip,ix,v,norms,r.row_index_in_file,r.atom)
                    assert np.isclose(grid.max(),r.activation,atol=1e-7) and grid.argmax()==r.peak
                    result.append({'atom':int(r.atom),'global_index':g,'image_uid':r.image_uid,'arm':r.arm,'source':r.source,
                        'stl_type_context':int(r.stl_type),'cell_id':str(int(r.cell_id)),'grid':grid.tolist(),'activation':float(grid.max()),'peak':int(grid.argmax()),
                        'image':f'../images/{g}.jpg','canonical_status':status,'status':'rendered'})
            except (OSError,ValueError) as e:
                for r in gg.itertuples():result.append({'atom':int(r.atom),'global_index':g,'arm':r.arm,'source':r.source,'status':'image unavailable','reason':str(e)})
            if not wants:break
    for g in wants.values():
        for r in by_g[g].itertuples():result.append({'atom':int(r.atom),'global_index':g,'arm':r.arm,'source':r.source,'status':'member unavailable'})
    rp=OUT/'shards'/(stem+'.json');I.atomic_json(rp,result)
    counts={'stem':stem,'examples':len(result),'rendered':sum(r['status']=='rendered' for r in result),'unique_images':len(images)}
    I.receipt(done,key,images+[rp],counts=counts);return counts


def fig(row):
    esc=html.escape
    if row['status']!='rendered':return f'<figure><p>{esc(row["status"])}</p></figure>'
    mx=max(row['grid']);rects=[]
    for i,v in enumerate(row['grid']):
        if v>0:rects.append(f'<rect x="{i%8*48}" y="{i//8*48}" width="48" height="48" fill="orangered" opacity="{.65*v/mx:.4f}"/>')
    return f'<figure><div class="photo"><img loading="lazy" src="{row["image"]}"><svg viewBox="0 0 384 384">{"".join(rects)}</svg></div><figcaption>{esc(row["arm"])} · {esc(row["source"])} · max {mx:.4f}<br>STL {row["stl_type_context"]} (context) · {esc(row["canonical_status"])}</figcaption></figure>'


def publish(rootkey):
    atoms=pd.read_parquet(G.ROOT/'atoms.parquet');by_atom={}
    notes_path=G.ROOT/'illustrative_reviews.json'
    notes=json.loads(notes_path.read_text())['reviews'] if notes_path.exists() else {}
    for p in sorted((OUT/'shards').glob('*.json')):
        if p.name.endswith('.done.json'):continue
        for r in json.loads(p.read_text()):by_atom.setdefault(r['atom'],[]).append(r)
    assert len(atoms)==I.M and atoms.atom.is_unique
    links_path=G.ROOT/'scene_links/links.parquet';links=pd.read_parquet(links_path) if links_path.exists() else None
    scene_words=pd.read_parquet(I.BASE/'interrogation/dinotxt_atom_pass/atom_terms.parquet').sort_values(['atom','rank']).groupby('atom').term.agg(list).to_dict()
    linkgroups={} if links is None else {int(a):g for a,g in links.groupby('region_atom')}
    (OUT/'pages').mkdir(exist_ok=True);index=[];products=[]
    css='body{font:16px/1.5 system-ui;background:#f4f2eb;color:#16382c;max-width:1120px;margin:32px auto;padding:0 20px}article{background:white;border:1px solid #ccc;padding:20px;margin:24px 0}a{color:#235942}.examples{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;max-width:384px}.photo{position:relative}img{width:100%;display:block}svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.plain svg{display:none}figcaption{font-size:12px}input{padding:10px;font-size:16px;width:90%}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:left}.note{background:#eee5cf;padding:12px}'
    for batch in range(0,I.M,64):
        cards=[]
        for r in atoms.iloc[batch:batch+64].itertuples():
            examples=by_atom.get(r.atom,[]);words=' / '.join(list(r.ranked_terms)[:6]);ll=linkgroups.get(r.atom)
            lines=[]
            if ll is not None:
                for q in ll.itertuples():
                    terms=' / '.join(scene_words.get(q.scene_atom,[])[:3]);lines.append(f'<li>Scene {q.scene_atom}: {html.escape(terms)}; discovery r {q.spatial_discovery_r:.3f}, later r {q.spatial_test_r:.3f}</li>')
            linktext='<ul>'+''.join(lines)+'</ul>' if lines else '<p>No supported scene partner in the selected review pool.</p>'
            note=notes.get(str(r.atom));note_html=''
            if note:
                note_html=f'<p class="note"><b>{html.escape(note["status"])}</b>: {html.escape(note["observation"])} <a href="../../render_smoke/images/{note["global_index"]}.jpg">Inspected photograph</a>. The inspected first-batch case may differ from the full-corpus examples below.</p>'
            cards.append(f'<article id="a{r.atom}"><h2>Atom {r.atom} · {html.escape(words)}</h2><p>{r.frames_present:,} valid firing images · {r.adaptive_places_present:,} places · {r.source_count} sources</p><p class="note">Measured word rankings; full semantic assessment pending. Existing capture-dependence flag: {r.nuisance_suspect}. Neither that flag nor STL context determines landscape eligibility.</p>{note_html}<div class="examples">{"".join(fig(e) for e in examples)}</div>{linktext}</article>')
            index.append({'atom':int(r.atom),'terms':words,'frames':int(r.frames_present),'places':int(r.adaptive_places_present),'sources':int(r.source_count),'photographs':sum(x['status']=='rendered' for x in examples),'url':f'pages/{batch//64:04d}.html#a{r.atom}'})
        page=OUT/'pages'/f'{batch//64:04d}.html'
        page.write_text(f'<!doctype html><html><head><meta charset="utf-8"><title>Global atom review {batch}–{min(batch+63,I.M-1)}</title><style>{css}</style></head><body><p><a href="../index.html">All atoms</a></p><h1>Landscape signal: all-atom review</h1><p>Every atom remains eligible. Strong and hash-sampled firing examples; available source diversity. Activation is regional support, not segmentation; colours scale within each example.</p><button onclick="document.body.classList.toggle(\'plain\')">Toggle activations</button>{"".join(cards)}</body></html>');products.append(page)
    data=json.dumps(index).replace('</','<\/');page=OUT/'index.html'
    page.write_text(f'<!doctype html><html><head><meta charset="utf-8"><title>Full dictionary landscape review</title><style>{css}</style></head><body><h1>All 32,768 atoms</h1><p>Evidence from all 16,576,564 images, with failed patch inputs explicitly masked. STL supplies context; it does not select the atoms.</p><p class="note">This is a photographic review inventory. The words and statistics are measured evidence; these entries are not automatically validated landscape meanings. All unreviewed and unsupported atoms remain visible.</p><p><a href="../summary.json">Full-corpus receipt summary</a></p><input id="query" placeholder="Search atom number or measured words" oninput="draw()"><p id="count"></p><table><thead><tr><th>Atom / measured words</th><th>Images</th><th>Places</th><th>Sources</th><th>Photos</th></tr></thead><tbody id="rows"></tbody></table><script>const atoms={data};function esc(s){{return String(s).replace(/[&<>"\']/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",\'"\':"&quot;","\'":"&#39;"}}[c]));}}function draw(){{let q=document.getElementById("query").value.toLowerCase(),f=atoms.filter(x=>(x.atom+" "+x.terms).toLowerCase().includes(q));document.getElementById("count").textContent=f.length+" atoms; showing up to 200 matching entries.";document.getElementById("rows").innerHTML=f.slice(0,200).map(x=>`<tr><td><a href="${{x.url}}">${{x.atom}} · ${{esc(x.terms)}}</a></td><td>${{x.frames.toLocaleString()}}</td><td>${{x.places.toLocaleString()}}</td><td>${{x.sources}}</td><td>${{x.photographs}}</td></tr>`).join("");}}draw();</script></body></html>');products.append(page)
    summary={'atoms':len(index),'atoms_with_photographs':sum(x['photographs']>0 for x in index),'rendered_examples':sum(x['photographs'] for x in index),'atoms_with_illustrative_visual_review':len(notes),'atoms_with_completed_semantic_assessment':0,'validated_landscape_names':0,'scene_links_available':links is not None}
    I.atomic_json(OUT/'summary.json',summary);products.append(OUT/'summary.json')
    I.receipt(OUT/'complete.json',I.digest([rootkey,'publish',I.ident(links_path,True) if links_path.exists() else None,I.ident(notes_path,True) if notes_path.exists() else None]),products,summary=summary);print(json.dumps(summary),flush=True)


def run(workers):
    assert json.loads((OUT/'certificate.json').read_text())['key']==identity()
    rootkey,sel=prepare();(OUT/'images').mkdir(exist_ok=True);(OUT/'shards').mkdir(exist_ok=True)
    tasks=[(stem.removesuffix('.pt'),g.to_dict('records'),rootkey) for stem,g in sel.groupby('embedding_file')]
    counts=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(render_shard,t) for t in tasks]):
            c=f.result();counts.append(c)
            if len(counts)%20==0:
                p={'shards_done':len(counts),'shards_total':len(tasks),'rendered_examples':sum(x['rendered'] for x in counts)};I.atomic_json(OUT/'progress.json',p);print(json.dumps(p),flush=True)
    publish(rootkey)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','run']);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    battery() if a.stage=='battery' else run(a.workers)
