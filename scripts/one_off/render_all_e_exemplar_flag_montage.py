#!/usr/bin/env python3
"""Post-hoc photo review of all-E holdout flags; never changes labels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
OUT = BASE / 'cross_source_region_exemplars/all_e_flag_review'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def main():
    d=pd.read_parquet(BASE/'cross_source_region_exemplars/cells.parquet')
    j=pd.read_parquet(BASE/'joint_nuisance_evaluation/cells.parquet',
                      columns=['global_index','cell','below_image_median_landscape'])
    d=d.merge(j,on=['global_index','cell'],validate='one_to_one')
    grouped=d.groupby('global_index').visual_label.agg(lambda x:set(x))
    all_e=d[d.global_index.map(lambda g:grouped[g]=={'E'})].copy()
    all_e['flag']=(all_e.joint_nuisance>=.2)&all_e.below_image_median_landscape&\
        (all_e.exemplar_nuisance_score>0)
    assert len(all_e)==51*64 and int(all_e.flag.sum())==71
    q=all_e.groupby(['global_index','image_uid','source']).flag.sum().reset_index()
    q=q[q.flag>0].sort_values(['source','global_index']).reset_index(drop=True)
    assert len(q)==17 and q.flag.sum()==71
    OUT.mkdir(exist_ok=True)
    receipts={}
    for start in range(0,len(q),6):
        canvas=Image.new('RGB',(3*520,2*286),'white')
        draw=ImageDraw.Draw(canvas)
        for pos,r in enumerate(q.iloc[start:start+6].itertuples()):
            x0=(pos%3)*520;y0=(pos//3)*286
            photo=BASE/'images'/f'{r.image_uid}.jpg'
            with Image.open(photo) as im:im=im.convert('RGB').resize((224,224))
            canvas.paste(im,(x0,y0));canvas.paste(im,(x0+240,y0))
            cells=all_e[all_e.global_index.eq(r.global_index)].sort_values('cell')
            assert np.array_equal(cells.cell.to_numpy(),np.arange(64))
            flagged=cells.flag.to_numpy().reshape(8,8)
            for y,x in zip(*np.where(flagged)):
                draw.rectangle((x0+240+x*28,y0+y*28,x0+240+(x+1)*28-1,
                                y0+(y+1)*28-1),outline='red',width=3)
            draw.text((x0+2,y0+231),f'{r.source}  g{r.global_index}  flags={r.flag}',fill='black')
            receipts[str(r.global_index)]=dict(source=r.source,image_uid=r.image_uid,
                photo_sha256=sha(photo),flagged_cells=cells.loc[cells.flag,'cell'].tolist())
        page=OUT/f'page_{start//6+1:02d}.jpg';canvas.save(page,quality=95)
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,photos=len(q),
        flags=int(q.flag.sum()),receipts=receipts,
        pages={p.name:sha(p) for p in sorted(OUT.glob('page_*.jpg'))}),indent=2)+'\n')
    print('all-E flag montage PASS 17 exact images 71 frozen-label flags')


if __name__=='__main__':main()
