#!/usr/bin/env python3
"""Post-hoc nuisance-removal/exterior-loss curves; no adopted threshold."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
IN=BASE/'rank_evaluation/cells.parquet'
OUT=BASE/'rank_evaluation/operating_curve'
QS=(.05,.10,.15,.20,.25,.30)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def run():
    x=pd.read_parquet(IN)
    assert len(x)==6144 and x.global_index.nunique()==96
    mixed=x.groupby('global_index').visual_label.agg(lambda z:set(z)>={'E','C'})
    y=x[x.global_index.isin(mixed[mixed].index)].copy()
    assert y.global_index.nunique()==43
    y['capture_rank']=y.groupby('global_index').capture_consistent.rank(pct=True,method='average')
    y['landscape_rank']=y.groupby('global_index').landscape_consistent.rank(pct=True,method='average')
    records=[]
    for q in QS:
        K=y.capture_rank>=1-q
        L=y.landscape_rank<=q
        choices={'old_bits':y.old_bit,
                 'capture_top':K,
                 'landscape_bottom':L,
                 'capture_or_landscape':K|L,
                 'old_or_capture':y.old_bit|K,
                 'old_or_both':y.old_bit|K|L}
        for name,flag in choices.items():
            for src,part in [('all',y),*list(y.groupby('source'))]:
                f=flag.loc[part.index]
                e=part.visual_label.eq('E');c=part.visual_label.eq('C');u=part.visual_label.eq('U')
                records.append(dict(quantile=q,rule=name,source=src,
                    photos=part.global_index.nunique(),E=int(e.sum()),C=int(c.sum()),U=int(u.sum()),
                    E_flagged=int((e&f).sum()),C_flagged=int((c&f).sum()),
                    U_flagged=int((u&f).sum())))
    d=pd.DataFrame(records)
    assert len(d)==len(QS)*6*9
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/'curve.csv',index=False)
    result=dict(complete=True,photos=43,quantiles=list(QS),
        inputs={str(p):sha(p) for p in (Path(__file__),IN,BASE/'rank_evaluation/complete.json')},
        product_sha256=sha(OUT/'curve.csv'),
        scope='Post-hoc selected-mixed-photo tradeoff, not a certified cutoff, scene gate or population rate.')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(d[(d.source=='all')&(d['quantile'].isin([.1,.2]))].to_string(index=False))


if __name__=='__main__':run()
