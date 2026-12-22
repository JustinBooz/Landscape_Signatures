#!/usr/bin/env python3
"""Locked atom-role candidate on the third blind E/C/U part panel."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import evaluate_within_image_atom_validation as E

BASE=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge'
OUT=BASE/'atom_rule_evaluation'
SPEC=ROOT/'v2/exterior_part_third_evaluation_20260925.md'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def save(path,obj):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)


def battery():
    assert roc_auc_score([0,0,1,1],[0,1,2,3])==1
    x=pd.Series([.1,.2,.3]);assert x.lt(x.median()).tolist()==[True,False,False]
    OUT.mkdir(exist_ok=True)
    save(OUT/'battery.json',dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('third challenge evaluator battery PASS 2')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={str(p):sha(p) for p in [SPEC,Path(__file__)]}
    label_receipt=json.loads((BASE/'cell_labels/complete.json').read_text())
    assert label_receipt['complete'] and label_receipt['photos']==80
    labels=BASE/'cell_labels/cells.parquet'
    assert label_receipt['products']['cells.parquet']==sha(labels)
    chosen=pd.read_parquet(BASE/'selected.parquet')
    assert len(chosen)==80 and chosen.global_index.is_unique
    roles,fields=E.atom_fields()
    scored,bits,code_inputs=E.scored_cells(chosen,roles,fields)
    d=scored.merge(pd.read_parquet(labels),on=['global_index','image_uid','source','cell'],
                   validate='one_to_one').merge(bits,on=['global_index','cell'],validate='one_to_one')
    assert len(d)==5120 and d.valid.all()
    assert d.visual_label.value_counts().to_dict()==label_receipt['counts']
    d['joint_nuisance']=d.capture_consistent+d.tunnel_associated
    d['below_image_median_landscape']=d.landscape_consistent.lt(
        d.groupby('global_index').landscape_consistent.transform('median'))
    d['candidate']=d.joint_nuisance.ge(.20)&d.below_image_median_landscape
    typ=d.groupby('global_index').visual_label.agg(lambda x:set(x))
    d['scene_type']=d.global_index.map(lambda g:
        'all_E' if typ[g]=={'E'} else 'no_E' if 'E' not in typ[g] else
        'mixed' if 'C' in typ[g] else 'E_U')
    stats=[]
    for (src,scene,label),q in d.groupby(['source','scene_type','visual_label']):
        stats.append(dict(source=src,scene_type=scene,visual_label=label,
            photos=q.global_index.nunique(),cells=len(q),
            candidate=int(q.candidate.sum()),old_bit=int(q.old_bit.sum())))
    stats=pd.DataFrame(stats)
    per=[]
    for (g,src),q in d.groupby(['global_index','source']):
        k=q[q.visual_label.isin(['E','C'])]
        if k.visual_label.nunique()!=2:continue
        y=k.visual_label.eq('C').to_numpy(np.uint8)
        per.append(dict(global_index=int(g),source=src,
            E=int((~y.astype(bool)).sum()),C=int(y.sum()),
            joint_auc_C=float(roc_auc_score(y,k.joint_nuisance)),
            candidate_C=int((k.candidate&k.visual_label.eq('C')).sum()),
            candidate_E=int((k.candidate&k.visual_label.eq('E')).sum()),
            old_C=int((k.old_bit&k.visual_label.eq('C')).sum()),
            old_E=int((k.old_bit&k.visual_label.eq('E')).sum())))
    p=pd.DataFrame(per)
    assert len(p)==label_receipt['mixed_photos']
    rng=np.random.default_rng(20260925)
    x=p[['joint_auc_C','candidate_C','candidate_E','C','E']].to_numpy(np.float64)
    boot=[]
    for _ in range(10000):
        q=x[rng.integers(len(x),size=len(x))]
        boot.append((q[:,0].mean(),q[:,1].sum()/q[:,3].sum(),
                     q[:,2].sum()/q[:,4].sum()))
    ci=np.quantile(np.asarray(boot),[.025,.975],axis=0)
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    stats.to_csv(OUT/'by_source.csv',index=False)
    report=dict(complete=True,photos=80,cells=5120,mixed_photos=len(p),
        equal_photo_joint_auc_C=float(p.joint_auc_C.mean()),
        mixed_C_suppressed=int(p.candidate_C.sum()),mixed_C=int(p.C.sum()),
        mixed_E_removed=int(p.candidate_E.sum()),mixed_E=int(p.E.sum()),
        mixed_photo_bootstrap_95=dict(auc=ci[:,0].tolist(),
            C_suppression_share=ci[:,1].tolist(),E_loss_share=ci[:,2].tolist()),
        source_auc={s:dict(photos=len(q),auc_C=float(q.joint_auc_C.mean()))
                    for s,q in p.groupby('source')},
        source_stats=stats.to_dict('records'),
        inputs={str(f):sha(f) for f in [SPEC,Path(__file__),BASE/'selected.parquet',
            labels,BASE/'cell_labels/complete.json',BASE/'render_complete.json',
            E.ROLES,E.ANCHORS]},
        code_inputs=code_inputs,
        products={name:sha(OUT/name) for name in ['cells.parquet','per_photo.csv','by_source.csv']},
        scope='Prospective third score-stratified source-balanced part challenge; not national prevalence or certified mask')
    save(OUT/'complete.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in
          ['inputs','code_inputs','products','source_stats']},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
