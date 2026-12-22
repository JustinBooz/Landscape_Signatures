#!/usr/bin/env python3
"""Prospective source-balanced hash sample, independent of candidate scores."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import select_exterior_part_third_challenge as T
import build_exterior_mask_v1 as M

T.OUT=M.OUT/'validation'
T.SPEC=M.SPEC
T.SALT=np.uint64(int.from_bytes(__import__('hashlib').sha256(
    b'exterior-mask-v1-independent-hash-20260925').digest()[:8],'little'))


def select():
    prior,paths=T.V.N.exclusions()
    panelroot=T.GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
    extra=[*T.PREVIOUS,panelroot/'exterior_part_third_challenge/selected.parquet',
           panelroot/'exterior_part_fourth_challenge/selected.parquet',
           panelroot/'label_free_exterior_reference_probe/reference_selected.parquet']
    for p in extra:
        assert p.exists();prior.update(pd.read_parquet(p,columns=['global_index']).global_index.astype(int))
    old=np.fromiter(sorted(prior),dtype=np.int64)
    valid=np.load(T.INDEX/'patch_decode_valid.npy',mmap_mode='r')
    inventory=json.loads((T.INDEX/'inventory.json').read_text())
    pool=[];counts={}
    for item in inventory:
        stem=item['stem'];src=T.source(stem)
        gi=np.load(M.L.CODES/f'{stem}.global_index.npy',mmap_mode='r')
        rows=gi[valid[gi]&T.V.distant(gi,old,10)]
        counts[src]=counts.get(src,0)+len(rows)
        if not len(rows):continue
        keys=T.hash64(rows);k=min(30,len(rows));ix=np.argpartition(keys,k-1)[:k]
        pool.append(pd.DataFrame(dict(global_index=rows[ix],hash_key=keys[ix],
                                     source=src,embedding_stem=stem)))
    candidates=pd.concat(pool,ignore_index=True)
    picked=[]
    for src,q in candidates.groupby('source'):
        used=set();n=0
        for r in q.sort_values(['hash_key','global_index']).itertuples():
            if r.embedding_stem in used:continue
            picked.append(r._asdict());used.add(r.embedding_stem);n+=1
            if n==10:break
        if n<10:
            # Some sources have fewer than ten eligible shards. Keep source
            # balance and require >1000 rows from already chosen images.
            for r in q.sort_values(['hash_key','global_index']).itertuples():
                if any(abs(int(r.global_index)-int(x['global_index']))<=1000
                       for x in picked if x['source']==src):continue
                picked.append(r._asdict());n+=1
                if n==10:break
        assert n==10,(src,n,q.embedding_stem.nunique(),counts[src])
    s=pd.DataFrame(picked).sort_values(['source','hash_key']).reset_index(drop=True)
    assert len(s)==80 and s.global_index.is_unique
    blocks=sorted({int(g)//131072 for g in s.global_index})
    cols=['global_index','image_uid','source','embedding_file','sample_key','image_type']
    meta=pd.concat([pd.read_parquet(T.INDEX/'metadata'/f'{i:04d}.parquet',columns=cols)
                    for i in blocks],ignore_index=True)
    s=s.merge(meta,on=['global_index','source'],validate='one_to_one')
    assert len(s)==80 and s.image_uid.is_unique and s.sample_key.is_unique
    assert (s.embedding_file.str.removesuffix('.pt')==s.embedding_stem).all()
    T.OUT.mkdir(exist_ok=True);p=T.OUT/'selected.parquet'
    if p.exists():pd.testing.assert_frame_equal(pd.read_parquet(p),s,check_exact=True)
    else:s.to_parquet(p,index=False)
    T.save(T.OUT/'selection_complete.json',dict(complete=True,photos=80,sources=8,shards=int(s.embedding_stem.nunique()),
        per_source=10,eligible_counts=counts,exclusions=len(prior),
        salt_hex=f'{int(T.SALT):016x}',selected_sha256=T.sha(p),
        inputs={str(p):T.sha(p) for p in [Path(__file__),Path(T.__file__),M.SPEC,
            T.INDEX/'inventory.json',T.INDEX/'patch_decode_valid.npy',*paths,*extra]},
        scope='Source-balanced hash sample; no atom or mask conditioning'))
    print('mask validation selected 80 photos in',s.embedding_stem.nunique(),'shards',flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('select','render')
    {'select':select,'render':T.render}[sys.argv[1]]()
