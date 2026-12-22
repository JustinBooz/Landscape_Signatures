#!/usr/bin/env python3
"""Exact decoder attribution for all eight partial F3-L external extremes."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common_caption_control_diagnostic import ROOT,sha
from score_f3_landscape_panel import BASE,identity
from trace_vitl_axis_atoms import parts

GP=ROOT/'graph_pipeline';SPEC=ROOT/'v2/f3_partial_axis_atom_trace_20260924.md'
SEP=GP/'outputs_v2_7b/landscape_content_separation_20260923'

def main():
    rng=np.random.default_rng(24);m=rng.random(7);W=rng.normal(size=(7,3));b=rng.normal(size=3);q=rng.normal(size=3);mu=rng.normal(size=3);keep=np.arange(7)%2==0
    a,o,s,_=parts(m,W,b,q,mu,keep);assert abs(a.sum()+o-s)<1e-12
    fit=BASE/'iso';assert not (fit/'complete.json').exists()
    gallery=fit/'partial_external_photographs';gr=json.loads((gallery/'complete.json').read_text())
    assert gr['complete'] and sha(gallery/'selection.parquet')==gr['selection_sha256']
    sel=pd.read_parquet(gallery/'selection.parquet')
    sel=sel[sel.bucket.isin(['negative_extreme','positive_extreme'])].copy()
    assert len(sel)==64 and sel.groupby(['axis_0based','bucket']).size().eq(4).all()
    panel=pd.read_parquet(fit/'partial_external_caption_preview/panel.parquet')
    assert panel.image_uid.is_unique
    joined=sel.merge(panel[['image_uid','global_index']],on='image_uid',how='left',validate='many_to_one')
    assert joined.global_index.notna().all()
    uids=sorted(joined.image_uid.unique());meta=pd.read_parquet(ROOT/'v2_data/caption_campaign/images_manifest.parquet',filters=[('image_uid','in',uids)])
    assert meta.image_uid.is_unique and set(meta.image_uid)==set(uids)
    md=meta.set_index('image_uid')
    atoms=SEP/'evidence_synthesis/atoms.parquet';tab=pd.read_parquet(atoms).sort_values('atom').set_index('atom')
    assert np.array_equal(tab.index.to_numpy(),np.arange(32768))
    tier=tab.tier.to_numpy();keep=~np.isin(tier,['capture-consistent','mixed'])
    params=GP/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt'
    p=torch.load(params,map_location='cpu',weights_only=False);W=p['W_dec'].numpy().astype(np.float64);b=p['b_dec'].numpy().astype(np.float64)
    assert W.shape==(32768,1024) and b.shape==(1024,)
    with np.load(fit/'iso_axes.npz') as z:Q=z['basis'][:,:8];mu=z['mean']
    assert Q.shape==(1024,8)
    source=GP/'outputs_v2_vitl_iso/embeddings_normed.mmap';before=identity(source)
    mm=np.memmap(source,mode='r',dtype=np.float16,shape=(16576564,1024))
    byfile=defaultdict(list)
    for uid in uids:byfile[md.loc[uid,'embedding_file']].append(uid)
    stored={};part_ids={};uid_to_row=panel.set_index('image_uid').global_index
    for filename,group in sorted(byfile.items()):
        path=SEP/'pooled_region_responses/parts'/filename.replace('.pt','.means.npz')
        ident=identity(path)
        with np.load(path) as z:
            gi=z['global_index'];ip=z['indptr'];ix=z['indices'];data=z['data'];observed=z['response_observed']
        assert identity(path)==ident;part_ids[str(path)]=ident
        for uid in group:
            row=int(uid_to_row.loc[uid])
            loc=np.flatnonzero(gi==row);assert len(loc)==1 and observed[int(loc[0])]
            j=int(loc[0]);m=np.zeros(len(W));m[ix[ip[j]:ip[j+1]]]=data[ip[j]:ip[j+1]]
            stored[uid]=(m,row)
    accum=defaultdict(list);examples=[]
    for r in joined.itertuples():
        atom_code,row=stored[r.image_uid];axis=int(r.axis_0based)
        contrib,offset,score,recon=parts(atom_code,W,b,Q[:,axis],mu,keep)
        exact=float(np.dot(recon,np.asarray(mm[row],np.float64))/np.linalg.norm(mm[row].astype(np.float64)))
        assert exact>.99999 and abs(contrib.sum()+offset-score)<1e-10
        side='positive' if r.bucket=='positive_extreme' else 'negative'
        accum[(axis,side)].append((contrib,offset,score))
        examples.append(dict(uid=r.image_uid,row=row,source=r.source,axis_0based=axis,pole=side,
                             saved_score=float(r.score),reconstructed_score=float(score),
                             score_abs_error=abs(float(r.score)-score),stored_cosine=exact,offset=offset))
    rows=[];deltas=[]
    for axis in range(8):
        av={side:(np.mean([v[0] for v in accum[axis,side]],axis=0),float(np.mean([v[1] for v in accum[axis,side]])),float(np.mean([v[2] for v in accum[axis,side]]))) for side in ['positive','negative']}
        d=av['positive'][0]-av['negative'][0];offset=av['positive'][1]-av['negative'][1];score=av['positive'][2]-av['negative'][2]
        assert abs(d.sum()+offset-score)<1e-10;deltas.append(d)
        top=[]
        for atom in np.argsort(-abs(d))[:20]:
            t=tab.loc[int(atom)]
            top.append(dict(atom=int(atom),signed_contribution=float(d[atom]),tier=str(t.tier),
                            geo_agreement_median=None if pd.isna(t.geo_agreement_median) else float(t.geo_agreement_median),
                            caption_terms_gemma4=str(t.terms_pos_gemma4_mapillary_expansion),
                            caption_terms_molmo2=str(t.terms_pos_molmo2_mapillary_expansion)))
        rows.append(dict(axis_0based=axis,pole_score_difference=score,offset_difference=offset,
                         tier_signed_contributions={str(t):float(d[tier==t].sum()) for t in np.unique(tier)},
                         top_absolute_contributions=top))
    out=fit/'partial_external_atom_trace';out.mkdir(exist_ok=True)
    np.save(out/'pole_atom_differences.npy',np.stack(deltas))
    report=dict(provisional=True,scope='Exact decoder attribution on four external extreme photographs per pole; not causal pixels, prevalence or semantic admission.',
                axes=rows,examples=examples,pooled_parts=part_ids,
                inputs={str(x):sha(x) for x in [gallery/'selection.parquet',fit/'iso_axes.npz',atoms,params,SPEC,Path(__file__)]},
                source_identity=before,max_score_abs_error=max(x['score_abs_error'] for x in examples),
                max_sum_error=max(abs(r['pole_score_difference']-r['offset_difference']-sum(r['tier_signed_contributions'].values())) for r in rows),
                min_stored_cosine=min(x['stored_cosine'] for x in examples),pole_atom_sha256=sha(out/'pole_atom_differences.npy'))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Traced',len(examples),'extreme uses;',len(uids),'unique images',flush=True)

if __name__=='__main__':main()
