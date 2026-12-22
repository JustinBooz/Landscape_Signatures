#!/usr/bin/env python3
"""Exact-photo audit of hash-first unlabeled reference images."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import render_mixed_atom_independent_challenge as R

BASE=ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/label_free_exterior_reference_probe'
OUT=BASE/'photo_audit'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def main():
    selection=json.loads((BASE/'selection_complete.json').read_text())
    assert selection['complete'] and selection['photos']==400
    s=pd.read_parquet(BASE/'reference_selected.parquet')
    q=pd.concat([x.sort_values(['hash_key','global_index']).head(5)
                 for _,x in s.groupby('source')],ignore_index=True)
    assert len(q)==40 and q.image_uid.is_unique
    meta=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
    blocks=sorted({int(g)//131072 for g in q.global_index})
    m=pd.concat([pd.read_parquet(meta/f'{k:04d}.parquet',
                columns=['global_index','image_uid','image_type']) for k in blocks],
                ignore_index=True)
    q=q.merge(m,on=['global_index','image_uid'],validate='one_to_one')
    assert len(q)==40
    OUT.mkdir(exist_ok=True)
    R.BASE=OUT
    evidence=R.photo_cache(q)
    products={}
    for src,g in q.groupby('source'):
        canvas=Image.new('RGB',(5*226,254),'white');draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(g.sort_values(['hash_key','global_index']).itertuples()):
            with Image.open(OUT/'images'/f'{row.image_uid}.jpg') as im:
                canvas.paste(im.convert('RGB'),(226*i,0))
            draw.text((226*i+2,230),f'g{row.global_index}',fill='black')
        dest=OUT/f'{src}.jpg';canvas.save(dest,quality=95);products[dest.name]=sha(dest)
    q.to_parquet(OUT/'selected.parquet',index=False)
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,photos=40,
        per_source=5,selection_sha256=sha(BASE/'reference_selected.parquet'),
        original_photo_provenance=evidence,products=products),indent=2)+'\n')
    print('label-free reference audit rendered 40 exact originals')


if __name__=='__main__':main()
