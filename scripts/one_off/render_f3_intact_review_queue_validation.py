#!/usr/bin/env python3
"""Prospective high/low review-queue photographs, no threshold fitting."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import audit_full_corpus_tunnel_candidates as T
from render_region_first_cohort_photo_review import held_rows
from summarize_full_corpus_region_evidence import source

BASE=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
OUT=BASE/'review_queue_validation'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
SUMMARY=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary'
CONTEXT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
PRIOR=GP/'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/photo_review/selected.parquet'
DEV=BASE/'cohort_photo_audit/selected.parquet'
SPEC=ROOT/'v2/f3_intact_review_queue_validation_20260925.md'


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def battery():
    uncertain=np.array([.169,.17,.04,.02],np.float32)
    tunnel=np.array([.01,.01,.05,.01],np.float32)
    night=np.array([.01,.01,.01,.05],np.float32)
    got=(uncertain>=.17)|(tunnel>=.05)|(night>=.05)
    assert got.tolist()==[False,True,True,True]
    d=pd.DataFrame(dict(source=['a']*3+['b']*3,stratum=['high','high','low']*2,
                        hash_key=[3,1,2,6,5,4]))
    q=d.sort_values('hash_key').groupby(['source','stratum']).head(1)
    assert len(q)==4 and q.hash_key.tolist()==[1,2,4,5]
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('review-queue selector battery PASS 3')


def select():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):sha(p) for p in (SPEC,Path(__file__))}
    pre=json.loads((BASE/'prepared.json').read_text())
    assert pre['complete'] and pre['eligible']==627521
    mask=np.load(BASE/'eligible.npy')
    align=pd.read_parquet(BASE/'alignment.parquet',columns=['global_index_7b_v2','image_uid'])
    assert len(mask)==len(align) and align.image_uid.is_unique
    frame=align.loc[mask].rename(columns={'global_index_7b_v2':'global_index'}).copy()
    held,paths=held_rows()
    for p in (PRIOR,DEV):held.update(pd.read_parquet(p,columns=['global_index']).global_index)
    frame=frame[~frame.global_index.isin(held)].copy()
    shard=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    frame['shard']=shard[frame.global_index.to_numpy(np.int64)]
    inv=json.loads((INDEX/'inventory.json').read_text())
    by={int(item['shard']):item['stem'] for item in inv}
    frame['source']=[source(by[int(s)]) for s in frame.shard]
    parts=[]
    for sid,g in frame.groupby('shard'):
        d=pd.read_parquet(SUMMARY/'parts'/(by[int(sid)]+'.parquet'),
                          columns=['global_index','mean_uncertain'])
        parts.append(d[d.global_index.isin(g.global_index)])
    roles=pd.concat(parts,ignore_index=True)
    frame=frame.merge(roles,on='global_index',validate='one_to_one')
    assert len(frame)>600000 and frame.mean_uncertain.notna().all()
    context=json.loads((CONTEXT/'complete.json').read_text())
    assert context['complete'] and context['rows']==16576564
    mm=np.load(CONTEXT/'scores.npy',mmap_mode='r')
    t=np.asarray(mm[frame.global_index.to_numpy(np.int64),:2],np.float32)
    frame['tunnel_motif']=t[:,0]
    frame['night_motif']=t[:,1]
    assert np.isfinite(t).all()
    frame['review_queue']=(frame.mean_uncertain.to_numpy(np.float32)>=.17)|(
        t[:,0]>=.05)|(t[:,1]>=.05)
    frame['stratum']=np.where(frame.review_queue,'high','low')
    frame['hash_key']=T.hash64(frame.global_index.to_numpy(np.uint64)+np.uint64(20261026))
    counts=frame.groupby(['source','stratum']).size()
    assert len(counts)==16 and (counts>=12).all(),counts
    chosen=frame.sort_values(['hash_key','global_index']).groupby(
        ['source','stratum'],group_keys=False).head(12)
    assert len(chosen)==192 and chosen.global_index.is_unique and chosen.image_uid.is_unique
    assert chosen.groupby(['source','stratum']).size().eq(12).all()
    return chosen.sort_values(['source','stratum','hash_key']).reset_index(drop=True),paths,counts


def metadata(selected):
    wanted=set(map(int,selected.global_index));bits=[]
    cols=['global_index','image_uid','source','embedding_file','sample_key','image_type']
    for block in sorted({g//131072 for g in wanted}):
        d=pd.read_parquet(INDEX/'metadata'/f'{block:04d}.parquet',columns=cols)
        bits.append(d[d.global_index.isin(wanted)])
    m=pd.concat(bits,ignore_index=True)
    assert len(m)==len(wanted) and m.global_index.is_unique
    out=selected.merge(m,on=['global_index','image_uid','source'],validate='one_to_one')
    assert len(out)==192
    return out


def render(selected,photos):
    products={}
    for src,group in selected.groupby('source'):
        rows=pd.concat((group[group.stratum=='high'].sort_values('hash_key'),
                        group[group.stratum=='low'].sort_values('hash_key')))
        assert len(rows)==24
        canvas=Image.new('RGB',(6*226,4*254),'white')
        draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(rows.itertuples()):
            x,y=(j%6)*226,(j//6)*254
            im=photos[row.image_uid].convert('RGB');im.thumbnail((224,224))
            canvas.paste(im,(x,y))
            draw.text((x+2,y+226),f'{row.stratum} u{row.mean_uncertain:.2f}',fill='black')
            draw.text((x+2,y+240),f'g{row.global_index}',fill='black')
        name=f'{src}.jpg';canvas.save(OUT/name,quality=93);products[name]=sha(OUT/name)
    return products


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'complete.json').exists():
        d=json.loads((OUT/'complete.json').read_text())
        assert d['complete'] and all(sha(OUT/p)==h for p,h in d['products'].items())
        print('review-queue validation checkpoint verified');return
    if (OUT/'selected.parquet').exists():
        selected=pd.read_parquet(OUT/'selected.parquet')
        _,held_paths=held_rows()
        counts=None
    else:
        selected,held_paths,counts=select()
        selected=metadata(selected)
        selected.to_parquet(OUT/'selected.parquet',index=False)
        (OUT/'cohort_counts.json').write_text(json.dumps({
            f'{a}:{b}':int(n) for (a,b),n in counts.items()},indent=2)+'\n')
    photos,provenance=T.images(selected)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    sheets=render(selected,photos)
    products={p:sha(OUT/p) for p in ('selected.parquet','cohort_counts.json','provenance.json')}
    products.update(sheets)
    receipt=dict(complete=True,photos=192,per_source_stratum=12,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'prepared.json',
            BASE/'eligible.npy',SUMMARY/'complete.json',CONTEXT/'complete.json',
            INDEX/'inventory.json',PRIOR,DEV,*held_paths)},products=products,
        scope='Prospective balanced photo audit of fixed review queue; no admission rule')
    (OUT/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('rendered 192 review-queue validation originals',flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
