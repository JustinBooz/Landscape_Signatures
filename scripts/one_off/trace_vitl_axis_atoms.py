#!/usr/bin/env python3
"""Exact additive decoder attribution for the frozen photographed K16 poles.

This explains representation arithmetic on selected examples, not causal image content.
"""
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
from explanatory_axes import cli as A


def parts(m,W,b,q,mu,keep):
    x=b+m[keep]@W[keep];norm=np.linalg.norm(x)
    if norm<=0:raise ValueError('Unobserved/zero reconstruction')
    atom=m*(W@q)*keep/norm
    offset=float(b@q/norm-mu@q)
    score=float((x/norm-mu)@q)
    return atom,offset,score,x/norm


def main():
    rng=np.random.default_rng(0);m=rng.random(9);W=rng.normal(size=(9,4));b=rng.normal(size=4);q=rng.normal(size=4);mu=rng.normal(size=4);keep=np.arange(9)%2==0
    atoms,offset,score,_=parts(m,W,b,q,mu,keep)
    assert abs(atoms.sum()+offset-score)<1e-12
    assert np.all(atoms[~keep]==0)
    assert abs(parts(m,W,b,q,mu,np.ones(9,bool))[2]-((b+m@W)/np.linalg.norm(b+m@W)-mu)@q)<1e-12
    src=GP/'outputs_v2_vitl_iso/explanatory_axes_20260924';out=src/'photographic_control_review_k16/atom_trace';out.mkdir(exist_ok=True)
    A.require_stage(src,'semantic_k16')
    rp=src/'photographic_control_review_k16/review.json';review=json.loads(rp.read_text())
    sep=GP/'outputs_v2_7b/landscape_content_separation_20260923'
    tp=sep/'evidence_synthesis/atoms.parquet';tab=pd.read_parquet(tp).sort_values('atom').set_index('atom');tier=tab.tier.to_numpy();keep=~np.isin(tier,['capture-consistent','mixed'])
    pp=GP/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
    params=torch.load(pp,map_location='cpu',weights_only=False);W=params['W_dec'].numpy().astype('float64');b=params['b_dec'].numpy().astype('float64')
    with np.load(src/'axes_k16.npz') as z:Q=z['basis'];mu=z['mean']
    mm=np.memmap(GP/'outputs_v2_vitl_iso/embeddings_normed.mmap',dtype='float16',mode='r',shape=(16576564,1024))
    uses=defaultdict(list)
    for row in review['axes']:
        for side in ['positive','negative']:
            for uid in row['poles'][side]['iso']['uids']:uses[uid].append((row['primary_axis_index'],side))
    groups=defaultdict(list)
    for uid in uses:groups[review['photographs'][uid]['embedding_file']].append(uid)
    accum=defaultdict(list);examples=[];sources={str(p):A.identity(p) for p in [rp,tp,pp,src/'axes_k16.npz']}
    for n,(ef,uids) in enumerate(sorted(groups.items()),1):
        p=sep/'pooled_region_responses/parts'/ef.replace('.pt','.means.npz');before=A.identity(p)
        with np.load(p) as z:
            gi=z['global_index'];ip=z['indptr'];ix=z['indices'];dd=z['data'];observed=z['response_observed']
        assert before==A.identity(p);sources[str(p)]=before
        for uid in uids:
            g=review['photographs'][uid]['row'];loc=np.flatnonzero(gi==g);assert len(loc)==1;row=int(loc[0]);assert observed[row]
            m=np.zeros(len(W));m[ix[ip[row]:ip[row+1]]]=dd[ip[row]:ip[row+1]]
            for axis,side in uses[uid]:
                a,o,s,x=parts(m,W,b,Q[:,axis],mu,keep);assert abs(a.sum()+o-s)<1e-10
                stored=np.asarray(mm[g],float);cos=float(x@stored/np.linalg.norm(stored));assert cos>.99999
                accum[(axis,side)].append((a,o,s))
                examples.append({'uid':uid,'axis':axis,'side':side,'score':s,'offset':o,'stored_cosine':cos})
        print(f'parts {n}/{len(groups)}',flush=True)
    rows=[];deltas=[];lines=['# Atom contributions to photographed poles','','Exact decoder-score decomposition on two fixed extreme photographs per pole. Not prevalence, causal pixel attribution, or a semantic admission rule. Offset and per-image normalization are retained.','']
    for axis in range(16):
        avg={side:(np.mean([v[0] for v in accum[axis,side]],axis=0),float(np.mean([v[1] for v in accum[axis,side]])),float(np.mean([v[2] for v in accum[axis,side]]))) for side in ['positive','negative']}
        d=avg['positive'][0]-avg['negative'][0];o=avg['positive'][1]-avg['negative'][1];s=avg['positive'][2]-avg['negative'][2];assert abs(d.sum()+o-s)<1e-10;deltas.append(d)
        ids=np.argsort(-abs(d))[:20];top=[]
        for atom in ids:
            t=tab.loc[int(atom)]
            top.append({'atom':int(atom),'signed_contribution':float(d[atom]),'tier':str(t.tier),'geo_agreement_median':None if pd.isna(t.geo_agreement_median) else float(t.geo_agreement_median),'caption_terms_gemma4':str(t.terms_pos_gemma4_mapillary_expansion),'caption_terms_molmo2':str(t.terms_pos_molmo2_mapillary_expansion)})
        row={'axis_index':axis,'pole_score_difference':s,'offset_difference':o,'tier_signed_contributions':{str(t):float(d[tier==t].sum()) for t in np.unique(tier)},'top_absolute_contributions':top};rows.append(row)
        lines.extend([f'## Axis {axis+1:02d}',f'Pole score difference {s:.6f}; offset contribution {o:.6f}.',f'Tier signed contributions: {row["tier_signed_contributions"]}','', '| Atom | Tier | Signed contribution |','|---|---|---:|']+[f'| {v["atom"]} | {v["tier"]} | {v["signed_contribution"]:.6f} |' for v in top]+[''])
    np.save(out/'axis_atom_pole_differences.npy',np.stack(deltas))
    report={'scope':'Frozen selected extremes only; exact normalized decoder score decomposition, not causal or semantic attribution','arithmetic_checks':3,'inputs':sources,'examples':examples,'axes':rows}
    A.atomic_json(out/'report.json',report);(out/'report.md').write_text('\n'.join(lines)+'\n');A.atomic_json(out/'complete.json',{'complete':True,'axes':16,'unique_photos':len(uses),'max_sum_error':max(abs(r['pole_score_difference']-r['offset_difference']-sum(r['tier_signed_contributions'].values())) for r in rows),'report':A.identity(out/'report.json'),'script':A.identity(Path(__file__))})
    print(out,flush=True)


if __name__=='__main__':main()
