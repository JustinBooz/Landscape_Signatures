#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_iso'
P=BASE/'common_axis_panel_20260924'
C=BASE/'caption_payload_correction_20260924'
TERMS='dashboard windshield wiper glare blur blurry tunnel fog night snow forest tree rock building field water'.split()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def center(a,w,g=None):
    a=np.asarray(a,float).copy()
    if a.ndim==1:a=a[:,None]
    if g is None:return a-np.average(a,axis=0,weights=w)
    for v in np.unique(g):
        m=g==v;a[m]-=np.average(a[m],axis=0,weights=w[m])
    return a

def corr(x,y,w,g=None):
    x=center(x,w,g);y=center(y,w,g)
    denom=np.sqrt(np.sum(w[:,None]*x*x,axis=0)[:,None]*np.sum(w[:,None]*y*y,axis=0)[None,:])
    return np.divide(x.T@(w[:,None]*y),denom,out=np.full_like(denom,np.nan),where=denom>1e-20)

def main():
    x=np.array([0.,1.,2.,3.]);w=np.ones(4)
    assert np.allclose(corr(x,x,w),1)
    assert np.isnan(corr(x,np.ones(4),w)).all()
    g=np.array([0,0,1,1]);assert np.allclose(center(x,w,g).ravel(),[-.5,.5,-.5,.5])
    assert np.allclose(corr(x,x+np.array([5,5,20,20]),w,g),1)
    rec=json.loads((P/'complete.json').read_text())
    for n,h in rec['products'].items():assert sha(P/n)==h
    cr=json.loads((C/'complete.json').read_text());assert sha(C/'caption_terms_cache.parquet')==cr['product_sha256']
    pool=pd.read_parquet(P/'pool.parquet');captions=pd.read_parquet(C/'caption_terms_cache.parquet')
    assert not captions.duplicated(['image_uid','model']).any()
    frames={n:np.load(P/f'{n}.npy').astype(float) for n in ['F3','FD','rec_in_rec_K16','iso_in_rec_K16','lo_in_rec_K16']}
    assert all(np.isfinite(a).all() for a in frames.values())
    records=[];coverage={}
    for model in sorted(captions.model.unique()):
        model_rows=captions[captions.model==model]
        nonempty=model_rows.terms.map(len)>0
        cp=model_rows[nonempty].set_index('image_uid')
        mask=pool.fold.isin([2,3])&pool.image_uid.isin(cp.index)
        rows=np.flatnonzero(mask);sub=pool.iloc[rows]
        terms=[set(t) for t in cp.loc[sub.image_uid,'terms']]
        y=np.array([[t in ts for t in TERMS] for ts in terms],float)
        w=sub.scene_weight.to_numpy();g=sub.source.to_numpy()
        coverage[model]={'captions':len(rows),'empty_term_records_excluded_in_full_cache':int((~nonempty).sum()),'positive_counts':dict(zip(TERMS,y.sum(0).astype(int).tolist()))}
        for name,a in frames.items():
            for mode,groups in [('ordinary',None),('within_source',g)]:
                co=corr(a[rows],y,w,groups)
                for axis in range(co.shape[0]):
                    for j,t in enumerate(TERMS):
                        pos=int(y[:,j].sum());supported=pos>=30 and len(rows)-pos>=30
                        records.append(dict(model=model,frame=name,axis_0based=axis,mode=mode,term=t,n=len(rows),positive=pos,supported=supported,correlation=float(co[axis,j]) if supported else np.nan))
    out=P/'caption_control_diagnostic';out.mkdir(exist_ok=True)
    df=pd.DataFrame(records)
    df.to_parquet(out/'associations.parquet',index=False)
    selected=df[(df['mode']=='within_source') & df.model.isin(['gemma4','molmo2']) & df.frame.isin(['rec_in_rec_K16','iso_in_rec_K16','lo_in_rec_K16'])]
    pivot=selected.pivot(index=['model','term','axis_0based'],columns='frame',values='correlation').reset_index()
    peaks=[]
    for _,group in pivot.groupby(['model','term']):
        if group.rec_in_rec_K16.notna().any():
            peaks.append(group.loc[group.rec_in_rec_K16.abs().idxmax()])
    pd.DataFrame(peaks).to_json(out/'baseline_peak_descriptive.json',orient='records',indent=2)
    lines=['# Caption association sensitivity', '',
           'Within-source, scene-weighted associations on saved folds 2/3. Models remain separate.',
           'Each row chooses its largest absolute baseline correlation AFTER observation, then retains that axis across arms. This is descriptive selection, not a significance test or an independent validation.',
           'Empty descriptions excluded. Caption terms are imperfect scene-level proxies; association is not causal attribution or landscape purity.', '',
           '| Model | Literal term | Fixed axis (1-based) | Full | Capture/mixed removed | Landscape-tier only |',
           '|---|---|---:|---:|---:|---:|']
    for r in peaks:
        lines.append(f"| {r['model']} | {r['term']} | {int(r['axis_0based'])+1} | {r['rec_in_rec_K16']:.3f} | {r['iso_in_rec_K16']:.3f} | {r['lo_in_rec_K16']:.3f} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    result=dict(complete=True,coverage=coverage,records=len(records),terms=TERMS,
                panel_receipt_sha256=sha(P/'complete.json'),caption_sha256=cr['product_sha256'],
                script_sha256=sha(__file__),spec_sha256=sha(ROOT/'v2/common_caption_control_diagnostic_20260924.md'),
                product_sha256=sha(out/'associations.parquet'),
                scope='Retrospective saved folds 2/3, literal caption probes, not semantic truth or causal nuisance isolation.')
    (out/'complete.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(coverage,indent=2))

if __name__=='__main__':main()
