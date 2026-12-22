#!/usr/bin/env python3
"""Render exact original-photo contact sheets for sparse atom-token poles."""
import argparse
import hashlib
import html
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
import corpus_tars
from s37c_region_crop_select import square518
import build_exterior_mask_v1 as M

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925'
MAN=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/manifest.parquet'

def highlight(im,bits,cell):
    base=square518(im.convert('RGB')).convert('RGBA')
    layer=Image.new('RGBA',base.size,(0,0,0,0));d=ImageDraw.Draw(layer)
    for c in range(64):
        r,col=divmod(c,8)
        box=(round(col*518/8),round(r*518/8),round((col+1)*518/8),round((r+1)*518/8))
        if not (int(bits)>>c)&1:d.rectangle(box,fill=(15,25,20,210))
    r,col=divmod(cell,8)
    box=(round(col*518/8),round(r*518/8),round((col+1)*518/8),round((r+1)*518/8))
    d.rectangle(box,outline=(255,109,15,255),width=7)
    return Image.alpha_composite(base,layer).convert('RGB')

def run(candidates):
    candidates=Path(candidates).resolve()
    inventory=json.loads(candidates.read_text())
    assert inventory['complete']
    groups=defaultdict(list)
    for rec in inventory['records']:
        groups[(rec['source'],rec['axis'],rec['side'])].append(rec)
    chosen=[]
    for key,rows in sorted(groups.items()):
        # Eighth distinct photo within a capture cohort tempers one-off outliers.
        chosen.append(rows[min(7,len(rows)-1)])
    wants=defaultdict(list)
    for rec in chosen:wants[int(rec['original_global_index'])].append(rec)
    dest=OUT/f'photo_review_{candidates.stem}'
    dest.mkdir(exist_ok=True,parents=True);(dest/'images').mkdir(exist_ok=True)
    fields=['image_uid','embedding_file','sample_key','image_type','source',
            'original_global_index','lv95_easting','lv95_northing']
    table=pq.read_table(MAN,columns=fields,
        filters=[('original_global_index','in',list(wants))]).to_pandas()
    assert table.original_global_index.is_unique and set(table.original_global_index)==set(wants)
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    archives=defaultdict(list)
    for row in table.itertuples():archives[row.embedding_file].append(row)
    cards=[]
    for no,(file,rows) in enumerate(sorted(archives.items()),1):
        wanted={corpus_tars.member_name(row):row for row in rows}
        assert len(wanted)==len(rows)
        archive,path,status=corpus_tars.open_tar(embedding_file=file)
        with archive:
            for member in archive:
                row=wanted.pop(member.name,None)
                if row is None:continue
                raw=archive.extractfile(member).read()
                original_row=int(row.original_global_index)
                with Image.open(io.BytesIO(raw)) as im:
                    original=square518(im.convert('RGB'));original.thumbnail((220,220))
                    orig_path=dest/'images'/f'{original_row}_original.jpg'
                    original.save(orig_path,quality=86)
                    for rec in wants[original_row]:
                        assert (int(bits[original_row])>>rec['cell'])&1
                        view=highlight(im,bits[original_row],rec['cell'])
                        view.thumbnail((220,220))
                        token_name=f"{original_row}_a{rec['axis']}_{rec['side']}_token.jpg"
                        view.save(dest/'images'/token_name,quality=86)
                        cards.append(dict(rec,image_uid=row.image_uid,
                            manifest_source=row.source,archive=str(path),member=member.name,
                            resolver=status,raw_sha256=hashlib.sha256(raw).hexdigest(),
                            kept=int(int(bits[original_row]).bit_count()),
                            easting=float(row.lv95_easting),northing=float(row.lv95_northing),
                            original_file=orig_path.name,token_file=token_name))
                if not wanted:break
        assert not wanted,(file,list(wanted)[:3])
        if no%20==0:print('sparse atom photo archives',no,'/',len(archives),flush=True)
    axes=sorted({r['axis'] for r in cards})
    pages=[]
    for axis in axes:
        ar=[r for r in cards if r['axis']==axis]
        ordered=sorted(ar,key=lambda x:(0 if x['side']=='negative' else 1,x['source']))
        sheet=Image.new('RGB',(1760,1040),'#f4f2ec');d=ImageDraw.Draw(sheet)
        for idx,rec in enumerate(ordered):
            x=(idx%4)*440;y=(idx//4)*260
            with Image.open(dest/'images'/rec['original_file']) as im:sheet.paste(im,(x,y))
            with Image.open(dest/'images'/rec['token_file']) as im:sheet.paste(im,(x+220,y))
            d.text((x+5,y+222),f"{rec['side']} | {rec['source'][:24]} | {rec['kept']}/64",fill='#17291f')
            d.text((x+5,y+239),f"score {rec['token_axis_score']:.3f} | cell {rec['row']},{rec['column']}",fill='#17291f')
        image_name=f'axis_{axis+1:03d}.jpg'
        sheet.save(dest/image_name,quality=86)
        pages.append(f'<section><h2>Numerical axis {axis+1}</h2><img src="{image_name}" alt="Source-balanced pole photographs"></section>')
    page='''<!doctype html><meta charset="utf-8"><title>Sparse atom-token axis review</title>
<style>body{font:15px system-ui;background:#f4f2ec;color:#182820;max-width:1800px;margin:auto;padding:18px}section{background:white;padding:15px;margin:20px 0}img{max-width:100%;height:auto}</style>
<h1>Sparse atom-token numerical pole review</h1><p>Every marked cell is a retained 8×8 token scored in the original 32,768-atom space. Eight source cohorts per pole. These are review candidates, not accepted axis names or an axis-count decision.</p>'''+''.join(pages)
    (dest/'index.html').write_text(page)
    M.save(dest/'photos.json',dict(records=cards,
        candidates_sha256=M.sha(candidates)))
    M.save(dest/'complete.json',dict(complete=True,axes=len(axes),photographs=len(cards),
        candidate_sha256=M.sha(candidates),manifest_sha256=M.sha(MAN),
        index_sha256=M.sha(dest/'index.html')))
    print('sparse atom photo review ready',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidates',required=True)
    run(p.parse_args().candidates)
