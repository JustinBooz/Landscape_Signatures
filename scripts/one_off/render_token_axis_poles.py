#!/usr/bin/env python3
"""Illustrate direct retained-region axis poles with exact archive photographs."""
import hashlib
import html
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
import corpus_tars
from s37c_region_crop_select import square518
import build_exterior_mask_v1 as M
import select_token_axis_exemplars as S

OUT=S.OUT/'photographic_review'
MAN=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/manifest.parquet'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def highlight(im,bits,cell):
    im=square518(im.convert('RGB'))
    base=im.convert('RGBA');overlay=Image.new('RGBA',base.size,(0,0,0,0));draw=ImageDraw.Draw(overlay)
    for c in range(64):
        r,col=divmod(c,8)
        box=(round(col*518/8),round(r*518/8),round((col+1)*518/8),round((r+1)*518/8))
        if not (int(bits)>>c)&1:draw.rectangle(box,fill=(15,25,20,210))
    r,col=divmod(cell,8)
    box=(round(col*518/8),round(r*518/8),round((col+1)*518/8),round((r+1)*518/8))
    draw.rectangle(box,outline=(255,109,15,255),width=7)
    return Image.alpha_composite(base,overlay).convert('RGB')

def battery():
    im=Image.new('RGB',(518,518),'white')
    out=highlight(im,np.uint64(1),0)
    assert out.getpixel((400,400))[0]<100
    assert out.getpixel((2,2))[0]>200
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in [Path(__file__),S.OUT/'complete.json']}))
    print('token axis photo render battery PASS 2',flush=True)

def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['inputs']=={str(p):sha(p) for p in [Path(__file__),S.OUT/'complete.json']}
    selected=json.loads((S.OUT/'selection.json').read_text())['rows']
    wants={r['original_global_index']:r for r in selected}
    assert len(wants)==len(selected)
    fields=['image_uid','image_id','embedding_file','sample_key','image_type',
            'source','original_global_index','lv95_easting','lv95_northing']
    table=pq.read_table(MAN,columns=fields,
        filters=[('original_global_index','in',list(wants))]).to_pandas()
    assert table.original_global_index.is_unique and set(table.original_global_index)==set(wants)
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    records={};groups=defaultdict(list)
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'images').mkdir(exist_ok=True)
    for row in table.itertuples():
        rec=wants[int(row.original_global_index)]
        assert (int(bits[int(row.original_global_index)])>>rec['cell'])&1
        groups[row.embedding_file].append(row)
    for no,(file,rows) in enumerate(sorted(groups.items()),1):
        wanted={corpus_tars.member_name(row):row for row in rows}
        assert len(wanted)==len(rows)
        archive,path,status=corpus_tars.open_tar(embedding_file=file)
        with archive:
            for member in archive:
                if member.name not in wanted:continue
                row=wanted.pop(member.name);rid=int(row.original_global_index);rec=wants[rid]
                raw=archive.extractfile(member).read()
                with Image.open(io.BytesIO(raw)) as im:
                    original=square518(im.convert('RGB'))
                    view=highlight(im,bits[rid],rec['cell'])
                    original.thumbnail((320,320));view.thumbnail((320,320))
                    original.save(OUT/'images'/f'{row.image_uid}_original.jpg',quality=88)
                    view.save(OUT/'images'/f'{row.image_uid}_token.jpg',quality=88)
                records[rid]=dict(rec,image_uid=row.image_uid,
                    source_manifest=row.source,archive=str(path),member=member.name,
                    resolver=status,raw_sha256=hashlib.sha256(raw).hexdigest(),
                    kept=int(int(bits[rid]).bit_count()),easting=float(row.lv95_easting),
                    northing=float(row.lv95_northing))
                if not wanted:break
        assert not wanted,(file,list(wanted)[:3])
        if no%20==0:print('token-axis photos',no,'/',len(groups),flush=True)
    cards=[]
    for axis in range(S.POLES):
        poles=[]
        for side in ['negative','positive']:
            matches=sorted((r for r in records.values() if r['axis']==axis and r['side']==side),
                           key=lambda x:x['source'])
            figures=[]
            for r in matches:
                u=r['image_uid']
                figures.append('<figure><div><img src="images/'+u+'_original.jpg"><img src="images/'+u+
                    '_token.jpg"></div><figcaption>'+html.escape(r['source'])+' · cell '+
                    str(r['row'])+','+str(r['column'])+' · score '+f"{r['token_axis_score']:.3f}"+
                    ' · '+str(r['kept'])+'/64 retained</figcaption></figure>')
            poles.append('<section><h3>'+side+'</h3><div class="grid">'+''.join(figures)+'</div></section>')
        cards.append('<article><h2>Token axis '+str(axis+1)+'</h2>'+''.join(poles)+'</article>')
    page='''<!doctype html><meta charset="utf-8"><title>Retained token axis review</title>
<style>body{font:15px system-ui;background:#f4f2ec;color:#182820;max-width:1500px;margin:auto;padding:20px}article{background:white;padding:20px;margin:24px 0}section{margin:20px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}figure{margin:0;border:1px solid #ddd;padding:6px}figure div{display:grid;grid-template-columns:1fr 1fr;gap:4px}img{width:100%}figcaption{font-size:12px;margin-top:4px}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style>
<h1>Retained region-token axis photographs</h1><p>For each of eight capture cohorts, the eighth-strongest retained region token at each pole. Orange outlines identify the scored cell; dark cells were excluded by the exterior mask. These are numeric token directions and photographic review candidates, not accepted landscape names.</p>'''+''.join(cards)
    (OUT/'index.html').write_text(page)
    M.save(OUT/'photos.json',dict(records=list(records.values()),selection_sha256=sha(S.OUT/'selection.json')))
    M.save(OUT/'complete.json',dict(complete=True,photographs=len(records),axes=S.POLES,
        sources=len({r['source'] for r in records.values()}),
        products={str(p):sha(p) for p in [OUT/'index.html',OUT/'photos.json']},
        script_sha256=sha(__file__)))
    print('token axis photo review ready',OUT,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
