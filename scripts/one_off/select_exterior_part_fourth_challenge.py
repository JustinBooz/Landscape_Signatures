#!/usr/bin/env python3
"""Freeze and render an independent fourth challenge without opening scores."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import select_exterior_part_third_challenge as T

T.OUT=T.GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_fourth_challenge'
T.SPEC=ROOT/'v2/exterior_part_fourth_challenge_20260925.md'
T.SALT=np.uint64(int.from_bytes(hashlib.sha256(
    b'exterior-part-fourth-challenge-20260925-v1').digest()[:8],'little'))
T.PREVIOUS=[*T.PREVIOUS,
    T.GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge/selected.parquet']


def select():
    receipt=json.loads((T.OUT/'battery.json').read_text())
    assert receipt['complete'] and receipt['inputs']=={
        str(p):T.sha(p) for p in [T.SPEC,Path(T.__file__)]}
    prior,paths=T.V.N.exclusions()
    for path in T.PREVIOUS:
        assert path.exists(),path
        prior.update(pd.read_parquet(path,columns=['global_index']).global_index.astype(int))
    previous=np.fromiter(sorted(prior),dtype=np.int64)
    inventory=json.loads((T.INDEX/'inventory.json').read_text())
    assert len(inventory)==2028
    valid=np.load(T.INDEX/'patch_decode_valid.npy',mmap_mode='r')
    quantiles=T.reference_quantiles(inventory,valid)
    pool=[];counts={s:{k:0 for k in T.STRATA} for s in quantiles}
    for number,item in enumerate(inventory,1):
        stem=item['stem'];src=T.source(stem)
        q=pd.read_parquet(T.SUMMARY/f'{stem}.parquet',columns=T.FEATURES)
        g=q.global_index.to_numpy(np.int64)
        assert len(q)==item['frames']
        eligible=(q.valid_regions.to_numpy()==64)&valid[g]&T.V.distant(g,previous,10)
        for name,mask in T.strata(q,quantiles[src]).items():
            rows=g[eligible&mask];counts[src][name]+=len(rows)
            if not len(rows):continue
            keys=T.hash64(rows)
            k=min(20,len(rows));where=np.argpartition(keys,k-1)[:k]
            pool.append(pd.DataFrame(dict(global_index=rows[where],
                hash_key=keys[where],source=src,stratum=name,
                embedding_stem=stem)))
        if number%250==0:print('fourth candidate scan',number,'/2028',flush=True)
    candidates=pd.concat(pool,ignore_index=True)
    chosen=[]
    for src in sorted(quantiles):
        selected=[];shards=set()
        q=candidates[candidates.source.eq(src)]
        def add(row):
            g=int(row.global_index)
            if row.embedding_stem in shards or any(abs(g-int(x.global_index))<=1000
                                                  for x in selected):return False
            selected.append(row);shards.add(row.embedding_stem);return True
        for name in T.STRATA:
            for row in q[q.stratum.eq(name)].sort_values(
                    ['hash_key','global_index']).itertuples():
                if add(row):break
            assert len([r for r in selected if r.stratum==name])>=1,(src,name,counts[src][name])
        for row in q.sort_values(['hash_key','global_index']).itertuples():
            if len(selected)==10:break
            add(row)
        assert len(selected)==10,(src,len(selected))
        chosen.extend([r._asdict() for r in selected])
    selected=pd.DataFrame(chosen).sort_values(
        ['source','stratum','hash_key']).reset_index(drop=True)
    assert len(selected)==80 and selected.global_index.is_unique
    blocks=sorted({int(g)//131072 for g in selected.global_index})
    cols=['global_index','image_uid','source','embedding_file','sample_key','image_type']
    m=pd.concat([pd.read_parquet(T.INDEX/'metadata'/f'{i:04d}.parquet',columns=cols)
                 for i in blocks],ignore_index=True)
    selected=selected.merge(m,on=['global_index','source'],validate='one_to_one')
    assert len(selected)==80 and selected.image_uid.is_unique and selected.sample_key.is_unique
    assert (selected.embedding_file.str.removesuffix('.pt')==selected.embedding_stem).all()
    target=T.OUT/'selected.parquet'
    if target.exists():pd.testing.assert_frame_equal(pd.read_parquet(target),selected,check_exact=True)
    else:selected.to_parquet(target,index=False)
    T.save(T.OUT/'selection_complete.json',dict(complete=True,photos=80,sources=8,
        per_source=10,per_source_stratum_min=1,
        actual_strata={src:{k:int((q.stratum==k).sum()) for k in T.STRATA}
                       for src,q in selected.groupby('source')},
        shards=int(selected.embedding_stem.nunique()),previous_rows=len(prior),
        source_quantiles=quantiles,eligible_counts=counts,
        salt_hex=f'{int(T.SALT):016x}',
        inputs={str(p):T.sha(p) for p in [T.SPEC,Path(__file__),Path(T.__file__),
            T.INDEX/'inventory.json',T.INDEX/'patch_decode_valid.npy',*paths,*T.PREVIOUS]},
        selected_sha256=T.sha(target)))
    print('fourth challenge frozen',len(selected),'photos',
          selected.embedding_stem.nunique(),'shards')

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','select','render')
    stage=sys.argv[1]
    {'battery':T.battery,'select':select,'render':T.render}[stage]()
    if stage=='select':
        path=T.OUT/'fourth_driver_provenance.json'
        path.write_text(json.dumps(dict(complete=True,
            driver_sha256=T.sha(Path(__file__)),
            selector_sha256=T.sha(Path(T.__file__)),
            spec_sha256=T.sha(T.SPEC),
            salt_hex=f'{int(T.SALT):016x}',
            selected_sha256=T.sha(T.OUT/'selected.parquet')),
            indent=2)+'\n')
