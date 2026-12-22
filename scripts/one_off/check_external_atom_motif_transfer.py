#!/usr/bin/env python3
"""Held-out source-centred caption transfer of candidate region-atom motifs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import ROOT,C,sha,corr
from audit_nuisance_motif_candidates import PAT,OUT as FLAGS_OUT

GP=ROOT/'graph_pipeline';O7=GP/'outputs_v2_7b'
SEP=O7/'landscape_content_separation_20260923'
POOL=SEP/'pooled_region_responses/parts'
INDEX=O7/'landscape_signal_index_20260923'
PANEL=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso/partial_external_caption_preview'
SPEC=ROOT/'v2/external_atom_motif_transfer_20260924.md'
OUT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer'
FAMS=list(PAT)

def battery():
    x=np.array([[1.,0.],[2.,1.],[10.,0.],[11.,1.]])
    y=np.array([[0.,0.],[1.,1.],[0.,0.],[1.,1.]])
    c=corr(x,y,np.ones(4),np.array(['a','a','b','b']))
    assert np.allclose(np.diag(c),1)
    assert PAT['dashboard'].search('car dashboard') and not PAT['dashboard'].search('dashboarding')
    return dict(within_source_centering='pass',whole_word='pass')

def main():
    checks=battery();preview=json.loads((PANEL/'preview.json').read_text())
    assert preview['provisional'] and sha(PANEL/'panel.parquet')==preview['products']['panel.parquet']
    panel=pd.read_parquet(PANEL/'panel.parquet').sort_values('image_uid').reset_index(drop=True)
    assert len(panel)==20146 and panel.image_uid.is_unique and panel.global_index.is_unique
    flagrec=json.loads((FLAGS_OUT/'complete.json').read_text());assert flagrec['complete']
    flagpath=FLAGS_OUT/'atoms.parquet';assert sha(flagpath)==flagrec['products']['atoms.parquet']
    flags=pd.read_parquet(flagpath).sort_values('atom').reset_index(drop=True)
    assert len(flags)==32768 and np.array_equal(flags.atom.to_numpy(),np.arange(32768))
    mask=np.stack([flags[k].to_numpy(bool) for k in FAMS])
    inv=json.loads((INDEX/'inventory.json').read_text());assert len(inv)==2028
    by_shard={int(r['shard']):r['stem'] for r in inv}
    g=panel.global_index.to_numpy(np.int64)
    shard=np.load(INDEX/'native_shard.npy',mmap_mode='r')[g]
    local=np.load(INDEX/'native_local.npy',mmap_mode='r')[g]
    value=np.full((len(panel),len(FAMS)),np.nan,np.float32);observed=np.zeros(len(panel),bool)
    sourced={};used=[]
    for sid in np.unique(shard):
        sel=np.flatnonzero(shard==sid);stem=by_shard[int(sid)]
        p=POOL/f'{stem}.means.npz';rp=POOL/f'{stem}.done.json'
        r=json.loads(rp.read_text());assert r['output']['sha256']==sha(p),stem
        with np.load(p,allow_pickle=False) as z:
            gi=z['global_index'];ip=z['indptr'];ix=z['indices'];data=z['data'];obs=z['response_observed']
            assert np.array_equal(gi[local[sel]],g[sel]),stem
            for j,k in zip(sel,local[sel]):
                if not obs[k]:continue
                inds=ix[ip[k]:ip[k+1]];coef=data[ip[k]:ip[k+1]]
                assert np.isfinite(coef).all() and (coef>=0).all()
                total=float(coef.sum())
                if total<=0:continue
                value[j]=mask[:,inds]@coef.astype(np.float32)/total
                observed[j]=True
        used.append(dict(shard=int(sid),stem=stem,rows=len(sel),source_sha256=r['output']['sha256']))
    assert observed.sum()>0 and np.all(np.isfinite(value[observed]))
    for i,fam in enumerate(FAMS):panel[fam+'_mass_share']=value[:,i]
    panel['response_defined']=observed
    caprec=json.loads((C/'complete.json').read_text());cap=C/'caption_terms_cache.parquet'
    assert sha(cap)==caprec['product_sha256']
    captions=pd.read_parquet(cap);assert not captions.duplicated(['image_uid','model']).any()
    records=[]
    for model in sorted(captions.model.unique()):
        cp=captions[(captions.model==model)&captions.image_uid.isin(panel.image_uid)].set_index('image_uid')
        available=panel.image_uid.isin(cp.index)&observed
        sub=panel.loc[available].copy();terms=cp.loc[sub.image_uid,'terms']
        nonempty=terms.map(len).to_numpy()>0;sub=sub.loc[nonempty].copy();terms=terms.iloc[np.flatnonzero(nonempty)]
        if len(sub)==0:continue
        yy=np.array([[bool(any(PAT[f].search(str(t).lower()) for t in ts)) for f in FAMS] for ts in terms],float)
        xx=sub[[f+'_mass_share' for f in FAMS]].to_numpy(float);w=sub.scene_weight.to_numpy(float)
        co=corr(xx,yy,w,sub.source.to_numpy())
        for i,fam in enumerate(FAMS):
            pos=int(yy[:,i].sum());neg=len(sub)-pos
            records.append(dict(model=model,source='all_within_source',family=fam,n=len(sub),positive=pos,negative=neg,
                supported=pos>=30 and neg>=30,correlation=float(co[i,i]) if pos>=30 and neg>=30 else np.nan))
            for source,ii in sub.groupby('source').indices.items():
                p=int(yy[ii,i].sum());n=len(ii)-p
                localcorr=corr(xx[ii,i],yy[ii,i],w[ii])[0,0] if p>=30 and n>=30 else np.nan
                records.append(dict(model=model,source=source,family=fam,n=len(ii),positive=p,negative=n,
                    supported=p>=30 and n>=30,correlation=float(localcorr)))
    OUT.mkdir(parents=True,exist_ok=True)
    panel.to_parquet(OUT/'panel_scores.parquet',index=False)
    pd.DataFrame(records).to_parquet(OUT/'associations.parquet',index=False)
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,checks=checks,panel_rows=len(panel),defined=int(observed.sum()),
        source_parts=used,products={n:sha(OUT/n) for n in ['panel_scores.parquet','associations.parquet']},
        inputs={str(p):sha(p) for p in [PANEL/'preview.json',PANEL/'panel.parquet',FLAGS_OUT/'complete.json',flagpath,
            INDEX/'inventory.json',INDEX/'native_shard.npy',INDEX/'native_local.npy',cap,SPEC,Path(__file__)]},
        scope='Held-out caption motif transfer; no atom re-tiering or photograph classification.'),indent=2)+'\n')
    summary=pd.DataFrame(records);print('External motif panel',len(panel),'defined',int(observed.sum()))
    print(summary[(summary.source=='all_within_source')&(summary.family.isin(['tunnel_control','dashboard','windshield','night']))][['model','family','positive','correlation']].to_string(index=False))
if __name__=='__main__':main()
