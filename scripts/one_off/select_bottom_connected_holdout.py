#!/usr/bin/env python3
"""Freeze and render source-balanced photo controls for apparatus cue."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import render_mixed_atom_independent_challenge as R

POOL = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/source_balanced_region_context/selected_images.parquet'
PANEL = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
PRIOR = PANEL / 'mixed_atom_independent_challenge/selected.parquet'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
OUT = PANEL / 'bottom_connected_holdout'
SPEC = ROOT / 'v2/bottom_connected_holdout_audit_20260925.md'
SEED = 'bottom-connected-holdout-20260925-v1'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rank(source, row):
    return hashlib.sha256(f'{SEED}:{source}:{row}'.encode()).hexdigest()


def battery():
    assert rank('google', 1) == rank('google', 1)
    assert rank('google', 1) != rank('apple', 1)
    OUT.mkdir(exist_ok=True)
    (OUT / 'battery.json').write_text(json.dumps(dict(complete=True, checks=2,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('apparatus holdout selector battery PASS 2')


def select():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    pool=pd.read_parquet(POOL)
    assert len(pool)==4096 and pool.global_index.is_unique
    prior1=pd.read_parquet(PANEL/'selected.parquet',columns=['global_index'])
    prior2=pd.read_parquet(PRIOR,columns=['global_index'])
    excluded=set(prior1.global_index)|set(prior2.global_index)
    pool=pool[~pool.global_index.isin(excluded)].copy()
    pool['hash_rank']=[rank(s,int(g)) for s,g in
                       zip(pool.source,pool.global_index)]
    selected=pool.sort_values(['source','hash_rank','global_index']).groupby(
        'source',group_keys=False).head(12).copy()
    assert len(selected)==96 and selected.groupby('source').size().eq(12).all()
    assert not selected.global_index.isin(excluded).any()
    wanted=set(selected.global_index)
    pieces=[]
    cols=['global_index','image_uid','source','embedding_file',
          'sample_key','image_type']
    for block in sorted({int(g)//131072 for g in wanted}):
        d=pd.read_parquet(INDEX/'metadata'/f'{block:04d}.parquet',columns=cols)
        pieces.append(d[d.global_index.isin(wanted)])
    meta=pd.concat(pieces,ignore_index=True)
    assert len(meta)==96 and meta.global_index.is_unique
    selected=selected.merge(meta,on=['global_index','source'],validate='one_to_one')
    assert selected.image_uid.is_unique
    selected=selected.sort_values(['source','hash_rank']).reset_index(drop=True)
    selected.to_parquet(OUT/'selected.parquet',index=False)
    receipt=dict(complete=True,photos=96,per_source=12,
        overlap_with_prior=int(pd.read_parquet(POOL).global_index.isin(excluded).sum()),
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),POOL,
            PANEL/'selected.parquet',PRIOR,INDEX/'inventory.json')},
        selected_sha256=sha(OUT/'selected.parquet'),
        scope='Photo holdout selected without atom, model, caption or geodata score')
    (OUT/'selection_complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('selected 96 independent source-balanced photos')


def render():
    receipt=json.loads((OUT/'selection_complete.json').read_text())
    assert receipt['complete'] and receipt['photos']==96
    assert sha(OUT/'selected.parquet')==receipt['selected_sha256']
    selected=pd.read_parquet(OUT/'selected.parquet')
    R.BASE=OUT
    provenance=R.photo_cache(selected)
    assert len(provenance)==96
    products={}
    for source,group in selected.groupby('source'):
        group=group.sort_values('hash_rank')
        canvas=Image.new('RGB',(4*226,3*254),'white')
        draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(group.itertuples()):
            with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:
                photo=im.convert('RGB')
            x,y=(j%4)*226,(j//4)*254
            canvas.paste(photo,(x,y))
            draw.text((x+2,y+230),f'g{row.global_index}',fill='black')
        dest=OUT/f'{source}.jpg';canvas.save(dest,quality=94)
        products[dest.name]=sha(dest)
    result=dict(complete=True,photos=96,sources=8,
        selection_sha256=sha(OUT/'selected.parquet'),
        renderer_sha256=sha(Path(R.__file__)),
        original_photo_provenance=provenance,products=products,
        scope='Unreviewed exact originals; apparatus cue pending')
    (OUT/'render_complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('rendered 96 source-balanced originals')


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','select','render')
    {'battery':battery,'select':select,'render':render}[sys.argv[1]]()
