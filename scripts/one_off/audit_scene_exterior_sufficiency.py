#!/usr/bin/env python3
"""Threshold-free whole-view atom-evidence checks on frozen photo verdicts."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
BASE=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
SUMMARY=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/frame_summary/parts'
OUT=BASE/'scene_exterior_sufficiency_audit'
REVIEW160=ROOT/'v2/review_2026-09-25/f3_intact_cohort_review.md'
REVIEW192=ROOT/'v2/review_2026-09-25/f3_intact_queue_prospective_review.md'
BAD160={8765619,8743120,8904026,8870603,8877270,8921022,3114226,3484336,9680570}
BAD192={8293017,8768225,8763979,8743119,8741094,8768268,8772441,8760855,
        8904025,8993464,8835142,8774673,8937489,8863750,8867956,1666518,
        10081233,14123034,3179507,3095787,4493989,4106583,9334514,9140666,
        9708192,9002108}
FIELDS={'mean_landscape':-1,'mean_capture':1,'mean_tunnel':1,
        'mean_uncertain':1,'max_tunnel':1,'q90_tunnel':1}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,obj):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');os.replace(t,path)


def join_summary(selected):
    parts=[];fingerprints=[]
    selected=selected[['global_index','embedding_file','source']].copy()
    selected['stem']=selected.embedding_file.str.removesuffix('.pt')
    for stem,q in selected.groupby('stem',sort=True):
        path=SUMMARY/f'{stem}.parquet'
        d=pd.read_parquet(path)
        a=q.merge(d.drop(columns='source'),on='global_index',validate='one_to_one')
        assert len(a)==len(q) and a.valid_regions.eq(64).all()
        parts.append(a)
        fingerprints.append(dict(stem=stem,summary_sha256=sha(path)))
    result=pd.concat(parts,ignore_index=True)
    assert len(result)==len(selected) and result.global_index.is_unique
    return result,fingerprints


def auc_bad(y,x):
    assert len(y)==len(x) and set(np.unique(y))=={0,1}
    return float(roc_auc_score(y,x))


def battery():
    assert auc_bad(np.array([0,0,1,1]),np.array([0.,1.,2.,3.]))==1.
    assert len(BAD160)==9 and len(BAD192)==26
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (Path(__file__),REVIEW160,REVIEW192)}))
    print('scene-sufficiency audit battery PASS 3')


def panel(name,path,bad):
    chosen=pd.read_parquet(path)
    assert bad<=set(chosen.global_index.astype(int))
    d,fingerprints=join_summary(chosen)
    d['panel']=name;d['clear_failure']=d.global_index.isin(bad)
    assert int(d.clear_failure.sum())==len(bad)
    result={}
    for field,sign in FIELDS.items():
        values=(d[field].to_numpy(np.float64)*sign)
        y=d.clear_failure.to_numpy(np.uint8)
        assert np.isfinite(values).all()
        actual=auc_bad(y,values)
        rng=np.random.default_rng(20260925)
        good=values[y==0];fail=values[y==1]
        draws=[]
        for _ in range(5000):
            a=good[rng.integers(len(good),size=len(good))]
            b=fail[rng.integers(len(fail),size=len(fail))]
            draws.append(auc_bad(np.r_[np.zeros(len(a),np.uint8),np.ones(len(b),np.uint8)],
                                 np.r_[a,b]))
        result[field]=dict(auc_failure=actual,
            photo_bootstrap_95=[float(v) for v in np.quantile(draws,[.025,.975])],
            median_failure=float(d.loc[d.clear_failure,field].median()),
            median_other=float(d.loc[~d.clear_failure,field].median()))
    return d,fingerprints,result


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (Path(__file__),REVIEW160,REVIEW192)}
    panels=[('random160',BASE/'cohort_photo_audit/selected.parquet',BAD160),
            ('review_queue192',BASE/'review_queue_validation/selected.parquet',BAD192)]
    data=[];source_files=[];report={}
    for name,path,bad in panels:
        d,inputs,result=panel(name,path,bad)
        data.append(d);source_files+=inputs
        report[name]=dict(photos=len(d),clear_failures=len(bad),metrics=result)
    x=pd.concat(data,ignore_index=True)
    assert len(x)==352 and x[['panel','global_index']].duplicated().sum()==0
    x.to_parquet(OUT/'rows.parquet',index=False)
    receipt=dict(complete=True,panels=report,source_inputs=source_files,
        inputs={str(p):sha(p) for p in (Path(__file__),REVIEW160,REVIEW192,
            panels[0][1],panels[1][1])},
        product_sha256=sha(OUT/'rows.parquet'),
        scope='Clear-failure rank audit on previously read photos; random160 has conservative lower-bound failures; queue192 was selected on uncertain/motif evidence, so its uncertain AUC is selection-confounded. No exclusion threshold.')
    atomic_json(OUT/'complete.json',receipt)
    for name,item in report.items():
        print(name,item['photos'],item['clear_failures'],
            {k:round(v['auc_failure'],3) for k,v in item['metrics'].items()})


if __name__=='__main__':
    import sys
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
