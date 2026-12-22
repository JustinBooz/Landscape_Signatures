#!/usr/bin/env python
"""Frozen descriptive caption-context contrasts; no fit, labels or p-values."""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
import hashlib
import json
from pathlib import Path
import resource
import time
import numpy as np
import pandas as pd
from scipy import sparse

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/caption_evidence'
OUT=ROOT/'creator_balanced_corrected';PROTOCOL=ROOT/'contrast_protocol.json'

def identity(path):
    path=Path(path);s=path.stat();h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=h.hexdigest())

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write_json(path,value):
    temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n');temp.replace(path)

def physical_dedup(d):
    valid=d.physical_image_id.notna()&d.physical_image_id.ne('')
    return d.loc[valid].sort_values('global_index',kind='stable').drop_duplicates('physical_image_id',keep='first')

def context(creator,sequence):
    labels,c=np.unique(np.asarray(creator,str),return_inverse=True);C=len(labels)
    pair=pd.MultiIndex.from_arrays([creator,sequence]);q,q_labels=pd.factorize(pair,sort=True)
    Q=len(q_labels);_,first=np.unique(q,return_index=True);qc=c[first]
    n=np.bincount(q,minlength=Q);k=np.bincount(qc,minlength=C)
    w=1/(n[q]*k[c]);A=sparse.csr_matrix((w,(c,np.arange(len(c)))),shape=(C,len(c)))
    assert np.allclose(np.asarray(A.sum(1)).ravel(),1,rtol=0,atol=1e-12)
    return dict(c=c,q=q,qc=qc,C=C,Q=Q,labels=labels,A=A,n_images=np.bincount(c,minlength=C))

def arm_matrix(ctx,mask):
    c=ctx['c'];q=ctx['q'];n=np.bincount(q[mask],minlength=ctx['Q'])
    k=np.bincount(ctx['qc'][n>0],minlength=ctx['C']);where=np.flatnonzero(mask)
    weights=1/(n[q[mask]]*k[c[mask]])
    A=sparse.csr_matrix((weights,(c[mask],where)),shape=(ctx['C'],len(c)))
    assert np.allclose(np.asarray(A.sum(1)).ravel(),(k>0),rtol=0,atol=1e-12)
    return A,k

def on_off(T,Y,ctx):
    on=Y>0;Aon,kon=arm_matrix(ctx,on);Aoff,koff=arm_matrix(ctx,~on)
    pon=(Aon@T).toarray();poff=(Aoff@T).toarray();eligible=(kon>0)&(koff>0)
    delta=pon-poff;C=ctx['C'];K=int(eligible.sum());V=T.shape[1]
    total=delta[eligible].sum(0);effect=total/K if K else np.full(V,np.nan)
    low=np.full(V,np.inf);high=np.full(V,-np.inf);supported=np.zeros(V,np.int32)
    for creator in range(C):
        remaining=K-int(eligible[creator])
        if remaining:
            value=(total-delta[creator]*eligible[creator])/remaining
            low=np.minimum(low,value);high=np.maximum(high,value);supported+=1
    low[supported==0]=np.nan;high[supported==0]=np.nan
    return dict(effect=effect,on_prevalence=pon[eligible].mean(0) if K else np.full(V,np.nan),
      off_prevalence=poff[eligible].mean(0) if K else np.full(V,np.nan),loo_min=low,loo_max=high,loo_supported=supported,
      creator_eligible=eligible,creator_delta=delta,
      support=dict(eligible_creators=K,creators_without_both_arms=C-K,on_images=int(on.sum()),off_images=int((~on).sum()),
        on_sequences=int((kon.sum())),off_sequences=int(koff.sum()),on_creators=int((kon>0).sum()),off_creators=int((koff>0).sum())))

def correlation(cov,vy,vt,C):
    ok=(C>=2)&(vy>0)&(vt>0)
    out=np.divide(cov,np.sqrt(np.maximum(vy*vt,0)),out=np.full_like(cov,np.nan),where=ok)
    assert np.all(np.abs(out[np.isfinite(out)])<=1+1e-9),'Correlation bound failed'
    return np.clip(out,-1,1)

def term_means(T,ctx):
    """Weighted binary means, with exact constants certified by raw counts."""
    A=ctx['A'];tm=(A@T).toarray()
    incidence=A.copy();incidence.data[:]=1
    counts=(incidence@T).toarray()
    tm[counts==0]=0
    tm[counts==ctx['n_images'][:,None]]=1
    assert ((tm>=0)&(tm<=1)).all()
    return tm

def continuous(T,Y,ctx,tmean=None):
    A=ctx['A'];c=ctx['c'];C=ctx['C'];V=T.shape[1]
    tm=term_means(T,ctx) if tmean is None else tmean;ym=np.asarray(A@Y).ravel()
    ymin=np.full(C,np.inf);ymax=np.full(C,-np.inf);np.minimum.at(ymin,c,Y);np.maximum.at(ymax,c,Y)
    constant=ymin==ymax;dy=Y-ym[c];dy[constant[c]]=0
    centered_mean=np.asarray(A@dy).ravel()
    vy=np.asarray(A@(dy**2)).ravel()-centered_mean**2;vy=np.maximum(vy,0);vy[constant]=0
    vt=np.maximum(tm*(1-tm),0)
    cov=(A.multiply(dy)@T).toarray()-centered_mean[:,None]*tm
    cov[constant]=0
    cov[vt==0]=0
    sy=float(vy.sum());st=vt.sum(0);sc=cov.sum(0)
    average_cov=sc/C;average_y=sy/C;average_t=st/C
    r=correlation(average_cov,average_y,average_t,C)
    slope=average_cov/average_y if average_y>0 and C>=2 else np.full(V,np.nan)
    low=np.full(V,np.inf);high=np.full(V,-np.inf);supported=np.zeros(V,np.int32)
    varying_y=int((vy>0).sum());varying_t=(vt>0).sum(0)
    for creator in range(C):
        # Divide all remaining summed moments by C-1 before the same >0 rule;
        # the resulting standardized ratio otherwise cancels that denominator.
        rem=C-1
        if rem:
            remaining_y=max(sy-vy[creator],0)/rem if varying_y-int(vy[creator]>0)>0 else 0.
            remaining_t=np.maximum(st-vt[creator],0)/rem
            remaining_t[varying_t-(vt[creator]>0)==0]=0
            rr=correlation((sc-cov[creator])/rem,remaining_y,remaining_t,rem)
            ok=np.isfinite(rr);low[ok]=np.minimum(low[ok],rr[ok]);high[ok]=np.maximum(high[ok],rr[ok]);supported[ok]+=1
    low[supported==0]=np.nan;high[supported==0]=np.nan
    return dict(covariance=average_cov,response_variance=average_y,term_variance=average_t,slope=slope,r=r,
      loo_min=low,loo_max=high,loo_supported=supported,creator_covariance=cov,creator_response_variance=vy,
      creator_term_variance=vt,creator_response_varies=~constant,
      support=dict(creators=C,sequences=ctx['Q'],images=len(Y),response_varying_creators=int((~constant).sum()),
        constant_response_creators=int(constant.sum()),active_creators=int((ymax>0).sum())))

def term_matrix(terms):
    values=[sorted(set(map(str,row))) for row in terms];vocab=sorted({term for row in values for term in row})
    ids={word:j for j,word in enumerate(vocab)};lens=np.array([len(v) for v in values]);rows=np.repeat(np.arange(len(values)),lens)
    cols=np.fromiter((ids[t] for row in values for t in row),dtype=np.int32,count=int(lens.sum()))
    T=sparse.csr_matrix((np.ones(len(cols),np.float64),(rows,cols)),shape=(len(values),len(vocab)))
    assert (T.data==1).all()
    return T,np.asarray(vocab,str)

def battery():
    checks=[]
    def yes(name,value):assert value,name;checks.append(name)
    y=np.array([1,1,0,1,0,0,0.]);t=np.array([1,1,0,0,1,1,1.])
    Y=np.tile(y,2);T=sparse.csr_matrix(np.tile(t,2)[:,None]);c=np.repeat(['a','b'],7);s=np.tile(['s1']*3+['s2']*4,2)
    ctx=context(c,s);a=on_off(T,Y,ctx);b=continuous(T,Y,ctx)
    yes('hand oracle arm-specific sequence balancing',abs(a['effect'][0])<1e-12 and abs(a['on_prevalence'][0]-.5)<1e-12 and abs(a['off_prevalence'][0]-.5)<1e-12)
    yes('hand oracle continuous covariance and variances',abs(b['covariance'][0]-5/576)<1e-12 and abs(b['response_variance']-143/576)<1e-12 and abs(b['term_variance'][0]-119/576)<1e-12)
    yes('hand oracle continuous slope and r',abs(b['slope'][0]-5/143)<1e-12 and abs(b['r'][0]-5/np.sqrt(17017))<1e-12)
    other=continuous(sparse.csr_matrix(1-T.toarray()),Y,ctx)
    yes('signed complement negates effects',np.allclose(other['covariance'],-b['covariance']) and np.allclose(other['r'],-b['r']))
    rep=np.where(np.asarray(s)=='s1',5,2);cc=context(np.repeat(c,rep),np.repeat(s,rep))
    aa=on_off(sparse.csr_matrix(np.repeat(T.toarray(),rep,axis=0)),np.repeat(Y,rep),cc)
    bb=continuous(sparse.csr_matrix(np.repeat(T.toarray(),rep,axis=0)),np.repeat(Y,rep),cc)
    yes('within-sequence replication leaves hierarchical estimates unchanged',np.allclose(aa['effect'],a['effect']) and np.allclose(bb['covariance'],b['covariance']) and np.allclose(bb['r'],b['r']))
    cc=context(['a','a','b','b'],['q']*4)
    bb=continuous(sparse.csr_matrix([[0],[0],[1],[1.]]),np.array([1e12,1e12,2e12,2e12]),cc)
    yes('pure creator offset and large constants give zero covariance and unsupported r',np.all(bb['covariance']==0) and bb['response_variance']==0 and np.isnan(bb['r']).all())
    bb=continuous(sparse.csr_matrix([[0],[1],[0],[1.]]),np.array([0,1,2,2.]),cc)
    yes('constant response creator still contributes term variance',abs(bb['r'][0]-1/np.sqrt(2))<1e-12 and bb['term_variance'][0]==.25)
    bb=continuous(sparse.csr_matrix(np.ones((4,1))),np.array([0,1,0,1.]),cc)
    yes('constant term standardized association unsupported',np.isnan(bb['r']).all())
    aa=on_off(sparse.csr_matrix([[0],[1],[0],[1.]]),np.ones(4),cc)
    yes('no off arm is explicit unsupported',aa['support']['eligible_creators']==0 and np.isnan(aa['effect']).all())
    aa=on_off(T,Y,ctx);bb=continuous(T,Y,ctx)
    yes('two creators have undefined continuous LOO but defined binary LOO',bb['loo_supported'][0]==0 and aa['loo_supported'][0]==2)
    cc=context(np.repeat(['a','b','c','d','e','f'],2),['q']*12)
    aa=on_off(sparse.csr_matrix(np.tile([0.,1.],6)[:,None]),np.r_[0.,1.,np.ones(10)],cc)
    yes('LOCO includes omitted creators without both arms',aa['loo_supported'][0]==5 and aa['loo_min'][0]==1 and aa['loo_max'][0]==1)
    # Three creators permit direct leave-one-creator-out standardized comparison.
    c=np.repeat(['a','b','c'],7);s=np.tile(['s1']*3+['s2']*4,3);Y=np.r_[y,y*2,y*3];T=sparse.csr_matrix(np.r_[t,1-t,t][:,None]);ctx=context(c,s)
    aa=on_off(T,Y,ctx);bb=continuous(T,Y,ctx);ar=[];br=[]
    for creator in ['a','b','c']:
        keep=c!=creator;new=context(c[keep],s[keep]);ar.append(on_off(T[keep],Y[keep],new)['effect'][0]);br.append(continuous(T[keep],Y[keep],new)['r'][0])
    yes('analytic creator omission matches full recomputation',np.allclose([aa['loo_min'][0],aa['loo_max'][0]],[min(ar),max(ar)]) and np.allclose([bb['loo_min'][0],bb['loo_max'][0]],[min(br),max(br)]))
    d=pd.DataFrame(dict(global_index=[9,2,3],physical_image_id=['p','p','q']))
    yes('physical duplicates choose lowest native row',physical_dedup(d).global_index.tolist()==[2,3])
    tt,v=term_matrix([['x','x','y'],['x']]);yes('repeated caption term remains binary presence',tt.toarray().tolist()==[[1,1],[1,0]] and v.tolist()==['x','y'])
    cc=context(['a','a','b','b'],['q']*4);yy=np.array([0.,1.,0.,1.])
    positive=continuous(sparse.csr_matrix(yy[:,None]),yy,cc);negative=continuous(sparse.csr_matrix((1-yy)[:,None]),yy,cc)
    yes('separate family or route contexts retain opposite associations',positive['r'][0]==1 and negative['r'][0]==-1)
    for scale in [1e-8,1,1e8]:
        scaled=continuous(sparse.csr_matrix(yy[:,None]),yy*scale,cc)
        yes(f'response scale {scale:g} preserves support and r',np.allclose(scaled['r'],positive['r']) and np.allclose(scaled['slope']*scale,positive['slope']))
    cc=context(np.repeat(['a','b','c'],21),np.tile(['q']*7+['r']*14,3));yy=np.tile(np.arange(21,dtype=float),3)
    bb=continuous(sparse.csr_matrix(np.c_[np.ones(63),np.zeros(63)]),yy,cc)
    yes('unequal non-power-of-two sequence sizes certify exact constant terms',np.all(bb['term_variance']==0) and np.all(bb['covariance']==0) and np.isnan(bb['r']).all() and np.all(bb['loo_supported']==0))
    cc=context(np.repeat(['a','b','c'],2),['q']*6)
    bb=continuous(sparse.csr_matrix([[0],[1],[0],[0],[1],[1.]]),np.array([0.,1.,2.,2.,3.,3.]),cc)
    yes('omitting sole varying creator leaves exact unsupported moments',bb['loo_supported'][0]==2 and bb['loo_min'][0]==1 and bb['loo_max'][0]==1)
    return dict(status='PASS',checks=len(checks),tests=checks,script=identity(__file__))

def display_top(table,column,n=10):
    columns=['term',column,'term_images','term_creators','on_off_eligible_creators','continuous_response_varying_creators']
    pos=table[table[column]>0].sort_values([column,'term'],ascending=[False,True]).head(n)
    neg=table[table[column]<0].sort_values([column,'term'],ascending=[True,True]).head(n)
    return dict(positive=pos[columns].to_dict('records'),negative=neg[columns].to_dict('records'))

def run():
    start=time.perf_counter();protocol=json.loads(PROTOCOL.read_text());OUT.mkdir(exist_ok=True)
    for p in protocol['inputs']:assert identity(p['path'])==p,'Frozen protocol input drift'
    key=hashlib.sha256(json.dumps([identity(PROTOCOL),identity(__file__)],sort_keys=True).encode()).hexdigest()
    receipt=OUT/'complete.json'
    if receipt.exists():
        old=json.loads(receipt.read_text());assert old['key']==key
        for item in old['products']:assert identity(item['path'])==item
        print('Already complete',OUT);return
    cert=battery();write_json(OUT/'certificate.json',cert)
    original=pd.read_parquet(BASE_INPUT:=Path(protocol['inputs'][1]['path']))
    d=physical_dedup(original);dedup_removed=len(original)-len(d)
    mask=d.patch_decode_valid&d.physical_id_valid&d.sequence_valid&d.creator_valid
    d=d.loc[mask].sort_values('global_index').reset_index(drop=True)
    assert (d.groupby('sequence_id').creator_id.nunique()==1).all(),'Ambiguous actual-sequence creator'
    atoms=protocol['atoms'];Y=d[[f'atom_{a}' for a in atoms]].to_numpy(np.float64)
    assert np.isfinite(Y).all() and (Y>=0).all() and d.image_uid.is_unique and d.physical_image_id.is_unique
    cache=pd.read_parquet(protocol['inputs'][2]['path'],filters=[('model','in',protocol['families'])])
    assert not cache.duplicated(['image_uid','model']).any()
    summaries=[];products=[OUT/'certificate.json'];populations=[]
    for family in protocol['families']:
        fam=cache[cache.model==family].set_index('image_uid');present=d.image_uid.isin(fam.index).to_numpy()
        dd=d.loc[present].reset_index(drop=True);yy=Y[present]
        ordered=fam.reindex(dd.image_uid);assert not ordered.terms.isna().any()
        T,vocab=term_matrix(ordered.terms)
        for route in protocol['routes']:
            choose=(dd.source==route).to_numpy();sub=dd.loc[choose].reset_index(drop=True);tt=T[choose];responses=yy[choose]
            assert len(sub)>0
            ctx=context(sub.creator_id.to_numpy(),sub.sequence_id.to_numpy());tm=term_means(tt,ctx)
            term_images=np.asarray(tt.sum(0)).ravel().astype(np.int64);term_creators=(tm>0).sum(0)
            populations.append(dict(family=family,route=route,images=len(sub),sequences=ctx['Q'],creators=ctx['C'],terms=len(vocab),term_entries=int(tt.nnz),missing_family_captions=int(((d.source==route).to_numpy()&~present).sum())))
            for j,atom in enumerate(atoms):
                y=responses[:,j];a=on_off(tt,y,ctx);b=continuous(tt,y,ctx,tm)
                columns=dict(term=vocab,term_images=term_images,term_creators=term_creators,
                  term_on_images=np.asarray(tt[y>0].sum(0)).ravel().astype(np.int64),term_off_images=np.asarray(tt[y==0].sum(0)).ravel().astype(np.int64),
                  on_off_difference=a['effect'],on_prevalence=a['on_prevalence'],off_prevalence=a['off_prevalence'],
                  on_off_leave_one_creator_out_min=a['loo_min'],on_off_leave_one_creator_out_max=a['loo_max'],
                  on_off_leave_one_creator_out_defined=a['loo_supported'],on_off_leave_one_creator_out_undefined=ctx['C']-a['loo_supported'],
                  continuous_covariance=b['covariance'],continuous_term_variance=b['term_variance'],continuous_slope=b['slope'],continuous_r=b['r'],
                  continuous_leave_one_creator_out_min=b['loo_min'],continuous_leave_one_creator_out_max=b['loo_max'],
                  continuous_leave_one_creator_out_defined=b['loo_supported'],continuous_leave_one_creator_out_undefined=ctx['C']-b['loo_supported'])
                table=pd.DataFrame(columns);table['atom']=atom;table['family']=family;table['route']=route
                table['images']=len(sub);table['sequences']=ctx['Q'];table['creators']=ctx['C']
                table['on_off_eligible_creators']=a['support']['eligible_creators'];table['continuous_response_varying_creators']=b['support']['response_varying_creators'];table['continuous_response_variance']=b['response_variance']
                table['on_off_status']=np.where(np.isfinite(a['effect']),'defined descriptive difference','unsupported: no creator has both arms')
                table['continuous_status']=np.where(np.isfinite(b['r']),'defined descriptive association','unsupported: insufficient creators or constant response/term')
                path=OUT/f'{family}__{route}__atom_{atom}.parquet';temp=path.with_suffix('.parquet.tmp');table.to_parquet(temp,index=False);temp.replace(path);products.append(path)
                summaries.append(dict(atom=atom,family=family,route=route,results=str(path),on_off_support=a['support'],continuous_support=b['support'],
                  term_rows=len(table),unsupported_continuous_terms=int(table.continuous_r.isna().sum()),
                  on_off_display=display_top(table,'on_off_difference'),continuous_display=display_top(table,'continuous_r')))
                del table,a,b
    summary=dict(scope=protocol['scope'],key=key,protocol=identity(PROTOCOL),populations=populations,physical_duplicate_rows_removed=dedup_removed,
      original_native_pool=len(original),eligible_native_images=len(d),results=summaries,certificate=identity(OUT/'certificate.json'),
      qualifications=protocol['limitations']+['Collection routes share the Mapillary capture family; agreement is not independent-provider validation.',
       'Displayed terms are descriptive rankings with support, not admitted labels; all vocabulary rows and signs are retained in the Parquet files.',
       'Leave-one-creator-out ranges exclude undefined omissions numerically and report their exact count. They are not confidence intervals.'],
      seconds=time.perf_counter()-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    write_json(OUT/'summary.json',summary);products.append(OUT/'summary.json')
    lines=['# Creator-balanced full-scene caption context','',protocol['scope'],'',
      f"{len(d):,} eligible native Mapillary photographs; {cert['checks']} arithmetic checks passed. Responses are the existing caption-selected image maxima.",'',
      'These associations describe whole-scene context. They cannot name an activating image part or justify a landscape mask. Expansion and sequence are routes within the same capture family.','',
      '| Atom | Family | Route | Creators with ON and OFF | Creators with response variation | Leading ON–OFF terms | Leading continuous terms |',
      '|---:|---|---|---:|---:|---|---|']
    for item in summaries:
        def terms(name):return '; '.join(f"{x['term']} ({x['on_off_difference' if name=='on_off_display' else 'continuous_r']:.3f})" for x in item[name]['positive'][:5]).replace('|','&#124;') or 'unsupported / no positive difference'
        lines.append(f"| {item['atom']} | {item['family']} | {item['route']} | {item['on_off_support']['eligible_creators']} | {item['continuous_support']['response_varying_creators']} | {terms('on_off_display')} | {terms('continuous_display')} |")
    lines += ['','Negative effects and every measured term remain in the result tables. The JSON summary links each table and records support and omission sensitivity.','',
      '[Existing caption evidence and verbatim illustrated-photo captions](../evidence.json) · [Frozen protocol](../contrast_protocol.json)']
    report=OUT/'report.md';report.write_text('\n'.join(lines)+'\n');products.append(report)
    write_json(receipt,dict(key=key,products=[identity(p) for p in products]))
    print(json.dumps(dict(output=str(OUT),seconds=summary['seconds'],peak_rss_gib=summary['peak_rss_gib'],eligible_native_images=len(d),tables=len(summaries),populations=populations),indent=2),flush=True)

if __name__=='__main__':
    import sys
    if '--test' in sys.argv:print(json.dumps(battery(),indent=2))
    else:run()
