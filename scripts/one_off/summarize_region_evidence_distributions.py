#!/usr/bin/env python3
"""Whole-corpus source-aware score distributions and extreme review rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
BASE=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
OUT=BASE/'distribution'
SPEC=ROOT/'v2/full_corpus_region_distribution_20260924.md'
METRICS=('mean_capture','max_capture','mean_tunnel','max_tunnel','mean_landscape')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    complete=json.loads((BASE/'complete.json').read_text())
    assert complete['complete'] and complete['shards']==2028 and complete['frames']==16576564
    inventory=json.loads((INDEX/'inventory.json').read_text())
    assert len(inventory)==2028
    from summarize_full_corpus_region_evidence import source
    arrays={};extreme=[];counts={}
    for i,item in enumerate(inventory,1):
        stem=item['stem'];s=source(stem)
        d=pd.read_parquet(BASE/'parts'/f'{stem}.parquet',
                          columns=['global_index','valid_regions',*METRICS])
        assert len(d)==item['frames']
        good=d.valid_regions.to_numpy()>0
        counts.setdefault(s,[0,0]);counts[s][0]+=len(d);counts[s][1]+=int(good.sum())
        frame=d[good]
        if len(frame):
            for name in METRICS:
                arrays.setdefault((s,name),[]).append(frame[name].to_numpy(np.float32))
            for name in ('max_capture','max_tunnel'):
                # pandas' nlargest does not support the stored float16 dtype.
                ranked=frame[['global_index',name]].copy()
                ranked[name]=ranked[name].astype(np.float32)
                top=ranked.nlargest(min(20,len(ranked)),name)
                extreme.extend(dict(source=s,metric=name,global_index=int(r.global_index),
                                    score=float(getattr(r,name))) for r in top.itertuples())
        if i%200==0:print(i,'/2028',flush=True)
    assert sum(v[0] for v in counts.values())==16576564
    assert sum(v[1] for v in counts.values())==complete['valid_frames']
    records=[]
    for s in sorted(counts):
        for name in METRICS:
            a=np.concatenate(arrays[(s,name)])
            assert len(a)==counts[s][1] and np.isfinite(a).all()
            q=np.quantile(a,[.5,.9,.99,.999])
            records.append(dict(source=s,metric=name,frames=counts[s][0],
                                valid_frames=counts[s][1],p50=float(q[0]),
                                p90=float(q[1]),p99=float(q[2]),p999=float(q[3]),
                                mean=float(a.mean())))
    distribution=pd.DataFrame(records)
    e=pd.DataFrame(extreme).sort_values(['source','metric','score','global_index'],
                                        ascending=[True,True,False,True])
    e=e.drop_duplicates(['source','metric','global_index']).groupby(
        ['source','metric'],group_keys=False).head(20)
    assert len(e)==8*2*20
    OUT.mkdir(exist_ok=True)
    distribution.to_csv(OUT/'source_distribution.csv',index=False)
    e.to_parquet(OUT/'extreme_candidates.parquet',index=False)
    report=dict(complete=True,frames=16576564,valid_frames=complete['valid_frames'],
                sources=8,extreme_candidates=len(e),
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),BASE/'complete.json',
                        INDEX/'inventory.json']},
                products={p:sha(OUT/p) for p in ['source_distribution.csv','extreme_candidates.parquet']},
                scope='Corpus score distributions and deterministic extrema; no exterior mask or precision claim.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(distribution.to_string(index=False))


if __name__=='__main__':main()
