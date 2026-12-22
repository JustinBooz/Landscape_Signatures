#!/usr/bin/env python3
"""Frozen source-balanced originals at extremes of regional landscape-role share."""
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
import audit_full_corpus_tunnel_candidates as T
from render_region_first_cohort_photo_review import held_rows
from summarize_full_corpus_region_evidence import source

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925'
OUT = BASE / 'landscape_role_extremes'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
SUMMARY = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary'
PRIOR = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity/photo_review/selected.parquet'
DEV = BASE / 'cohort_photo_audit/selected.parquet'
QUEUE = BASE / 'review_queue_validation/selected.parquet'
SPEC = ROOT / 'v2/f3_intact_landscape_role_extremes_20260925.md'
SEED = np.uint64(2026092502)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def strata(frame):
    frame = frame.copy()
    frame['q90_landscape'] = frame.q90_landscape.astype(np.float32)
    q = frame.groupby('source').q90_landscape.quantile([.1, .9]).unstack()
    assert len(q) > 0 and q.notna().all().all()
    frame['q10'] = frame.source.map(q[.1])
    frame['q90'] = frame.source.map(q[.9])
    low = frame.q90_landscape <= frame.q10
    high = frame.q90_landscape >= frame.q90
    assert not (low & high).any()
    frame['stratum'] = np.where(low, 'low', np.where(high, 'high', 'middle'))
    return frame, q


def battery():
    x = pd.DataFrame({'source':['a']*20+['b']*20,
                      'q90_landscape':np.arange(40, dtype=np.float32)})
    y, q = strata(x)
    assert y.groupby(['source', 'stratum']).size().to_dict() == {
        ('a','low'):2, ('a','middle'):16, ('a','high'):2,
        ('b','low'):2, ('b','middle'):16, ('b','high'):2}
    assert q.loc['a',.1] < q.loc['a',.9]
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True, checks=4,
        inputs={str(p):sha(p) for p in (SPEC, Path(__file__))}), indent=2)+'\n')
    print('landscape-role-extremes selector battery PASS 4')


def select():
    cert = json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p):sha(p) for p in (SPEC, Path(__file__))}
    pre = json.loads((BASE/'prepared.json').read_text())
    assert pre['complete'] and pre['eligible'] == 627521
    mask = np.load(BASE/'eligible.npy')
    align = pd.read_parquet(BASE/'alignment.parquet',
                            columns=['global_index_7b_v2','image_uid'])
    assert len(mask) == len(align) and align.image_uid.is_unique
    frame = align.loc[mask].rename(columns={'global_index_7b_v2':'global_index'}).copy()
    held, paths = held_rows()
    for p in (PRIOR, DEV, QUEUE):
        held.update(pd.read_parquet(p, columns=['global_index']).global_index)
    frame = frame[~frame.global_index.isin(held)].copy()
    shard = np.load(INDEX/'native_shard.npy', mmap_mode='r')
    frame['shard'] = shard[frame.global_index.to_numpy(np.int64)]
    inv = json.loads((INDEX/'inventory.json').read_text())
    by = {int(item['shard']):item['stem'] for item in inv}
    frame['source'] = [source(by[int(s)]) for s in frame.shard]
    parts=[]
    for sid,g in frame.groupby('shard'):
        d=pd.read_parquet(SUMMARY/'parts'/(by[int(sid)]+'.parquet'),
                          columns=['global_index','q90_landscape','mean_landscape','mean_uncertain'])
        parts.append(d[d.global_index.isin(g.global_index)])
    roles=pd.concat(parts,ignore_index=True)
    frame=frame.merge(roles,on='global_index',validate='one_to_one')
    assert len(frame)>600000 and frame.q90_landscape.notna().all()
    frame,q=strata(frame)
    assert len(q)==8
    frame=frame[frame.stratum != 'middle'].copy()
    frame['hash_key']=T.hash64(frame.global_index.to_numpy(np.uint64)+SEED)
    counts=frame.groupby(['source','stratum']).size()
    assert len(counts)==16 and (counts>=12).all(),counts
    chosen=frame.sort_values(['hash_key','global_index']).groupby(
        ['source','stratum'],group_keys=False).head(12)
    assert len(chosen)==192 and chosen.global_index.is_unique and chosen.image_uid.is_unique
    assert chosen.groupby(['source','stratum']).size().eq(12).all()
    thresholds={str(src):{'q10':float(row[.1]),'q90':float(row[.9])}
                for src,row in q.iterrows()}
    return chosen.sort_values(['source','stratum','hash_key']).reset_index(drop=True),paths,counts,thresholds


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
        rows=pd.concat((group[group.stratum=='low'].sort_values('hash_key'),
                        group[group.stratum=='high'].sort_values('hash_key')))
        assert len(rows)==24
        canvas=Image.new('RGB',(6*226,4*254),'white')
        draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(rows.itertuples()):
            x,y=(j%6)*226,(j//6)*254
            im=photos[row.image_uid].convert('RGB');im.thumbnail((224,224))
            canvas.paste(im,(x,y))
            draw.text((x+2,y+226),f'{row.stratum} q{row.q90_landscape:.2f}',fill='black')
            draw.text((x+2,y+240),f'g{row.global_index}',fill='black')
        name=f'{src}.jpg';canvas.save(OUT/name,quality=93);products[name]=sha(OUT/name)
    return products


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'complete.json').exists():
        d=json.loads((OUT/'complete.json').read_text())
        assert d['complete'] and all(sha(OUT/p)==h for p,h in d['products'].items())
        print('landscape-role-extremes checkpoint verified');return
    if (OUT/'selected.parquet').exists():
        selected=pd.read_parquet(OUT/'selected.parquet')
        _,held_paths=held_rows()
    else:
        selected,held_paths,counts,thresholds=select()
        selected=metadata(selected)
        selected.to_parquet(OUT/'selected.parquet',index=False)
        (OUT/'cohort_counts.json').write_text(json.dumps({
            'counts':{f'{a}:{b}':int(n) for (a,b),n in counts.items()},
            'thresholds':thresholds},indent=2)+'\n')
    photos,provenance=T.images(selected)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    sheets=render(selected,photos)
    products={p:sha(OUT/p) for p in ('selected.parquet','cohort_counts.json','provenance.json')}
    products.update(sheets)
    receipt=dict(complete=True,photos=192,per_source_stratum=12,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'prepared.json',
            BASE/'eligible.npy',SUMMARY/'complete.json',INDEX/'inventory.json',
            PRIOR,DEV,QUEUE,*held_paths)},products=products,
        scope='Prospective equal-source extremes of q90 landscape-role share; review only')
    (OUT/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('rendered 192 landscape-role-extremes originals',flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
