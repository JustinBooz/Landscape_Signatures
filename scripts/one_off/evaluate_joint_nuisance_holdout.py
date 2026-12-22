#!/usr/bin/env python3
"""Locked prospective test of the post-label joint atom-role candidate."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import evaluate_within_image_atom_validation as E

BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
LABELS = BASE / 'cell_labels/cells.parquet'
OUT = BASE / 'joint_nuisance_evaluation'
SPEC = ROOT / 'v2/within_image_joint_nuisance_holdout_20260925.md'
RANK_GATE = .80
SOURCE_GATE = .70
THRESHOLDS = (.10,.15,.20,.25,.30)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def battery():
    y=np.array([0,0,1,1],np.uint8)
    assert roc_auc_score(y,[0,1,2,3])==1
    assert roc_auc_score(y,[3,2,1,0])==0
    assert set(THRESHOLDS)=={.10,.15,.20,.25,.30}
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('joint nuisance prospective evaluator battery PASS 3')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={str(p):sha(p) for p in (SPEC,Path(__file__))}
    labels_receipt=json.loads((BASE/'cell_labels/complete.json').read_text())
    assert labels_receipt['complete'] and labels_receipt['cells']==6144
    assert labels_receipt['products']['cells.parquet']==sha(LABELS)
    selected=pd.read_parquet(BASE/'selected.parquet')
    labels=pd.read_parquet(LABELS)
    assert len(selected)==96 and len(labels)==6144
    roles,fields=E.atom_fields()
    scores,bits,code_inputs=E.scored_cells(selected,roles,fields)
    d=scores.merge(labels,on=['global_index','image_uid','source','cell'],validate='one_to_one')
    d=d.merge(bits,on=['global_index','cell'],validate='one_to_one')
    assert len(d)==6144 and d.valid.all()
    assert d.visual_label.value_counts().to_dict()==labels_receipt['counts']
    d['joint_nuisance']=d.capture_consistent+d.tunnel_associated
    assert d.joint_nuisance.between(0,1+1e-6).all()
    d['below_image_median_landscape']=d.landscape_consistent.lt(
        d.groupby('global_index').landscape_consistent.transform('median'))
    per=[]
    for (g,source),q in d.groupby(['global_index','source']):
        definite=q[q.visual_label.isin(['E','C'])]
        if definite.visual_label.nunique()!=2:continue
        y=definite.visual_label.eq('C').to_numpy(np.uint8)
        per.append(dict(global_index=int(g),source=source,
            exterior_cells=int((definite.visual_label=='E').sum()),
            nuisance_cells=int(y.sum()),
            joint_auc_C=float(roc_auc_score(y,definite.joint_nuisance)),
            capture_auc_C=float(roc_auc_score(y,definite.capture_consistent)),
            low_landscape_auc_C=float(roc_auc_score(y,-definite.landscape_consistent))))
    p=pd.DataFrame(per)
    assert len(p)==labels_receipt['mixed_photos']
    values=p.joint_auc_C.to_numpy(np.float64)
    rng=np.random.default_rng(20260925)
    boot=values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1)
    source_stats={s:dict(photos=len(q),joint_auc_C=float(q.joint_auc_C.mean()),
                   capture_auc_C=float(q.capture_auc_C.mean()))
            for s,q in p.groupby('source')}
    overall_pass=bool(values.mean()>=RANK_GATE)
    source_pass=all(x['joint_auc_C']>=SOURCE_GATE for x in source_stats.values() if x['photos']>=3)
    scenes=d.groupby('global_index').visual_label.agg(lambda q:set(q))
    d['scene_type']=d.global_index.map(lambda g:
        'all_E' if scenes[g]=={'E'} else
        ('no_E' if 'E' not in scenes[g] else
         ('mixed' if 'C' in scenes[g] else 'E_U')))
    curve=[]
    for threshold in THRESHOLDS:
        candidate=d.joint_nuisance.ge(threshold)&d.below_image_median_landscape
        for (source,scene_type),q in d.assign(candidate=candidate).groupby(['source','scene_type']):
            for label in 'ECU':
                z=q[q.visual_label.eq(label)]
                curve.append(dict(threshold=threshold,source=source,scene_type=scene_type,
                    visual_label=label,cells=len(z),candidate_suppress=int(z.candidate.sum()),
                    old_bit_suppress=int(z.old_bit.sum())))
    d.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    pd.DataFrame(curve).to_csv(OUT/'tradeoff.csv',index=False)
    result=dict(complete=True,photos=96,mixed_photos=len(p),
        counts=labels_receipt['counts'],
        equal_photo_joint_auc_C=float(values.mean()),
        photo_bootstrap_95=[float(v) for v in np.quantile(boot,[.025,.975])],
        mean_capture_auc_C=float(p.capture_auc_C.mean()),
        mean_low_landscape_auc_C=float(p.low_landscape_auc_C.mean()),
        rank_gate_pass=overall_pass,source_gate_pass=source_pass,
        source_means=source_stats,
        source_uncertified=[s for s in sorted(selected.source.unique())
                            if s not in source_stats or source_stats[s]['photos']<3],
        code_inputs=code_inputs,
        inputs={str(q):sha(q) for q in (SPEC,Path(__file__),LABELS,
            BASE/'cell_labels/complete.json',BASE/'selected.parquet',
            BASE/'render_complete.json',E.ROLES,E.ANCHORS)},
        products={name:sha(OUT/name) for name in ('cells.parquet','per_photo.csv','tradeoff.csv')},
        scope='Independent selected prospective part-ranking test; single-reader labels. Threshold curve is descriptive, not a certified mask or national error rate.')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('code_inputs','inputs','products')},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
