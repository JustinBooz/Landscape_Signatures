#!/usr/bin/env python3
"""Bounded independent Step5 native result check; only listed eligible source rows.

For each bank, recompute three unit targets and moments from contributor rows.
For 7b only, solve M4 outer-0/2km ridge normal equations independently and
compare every saved selected-EDF unit error. No production fit/predict imports.
"""
from __future__ import annotations
import argparse, hashlib, json, os, resource, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT=Path('/home/jubooz/landscape_signatures')
E=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229')
U=E/'units'; C=E/'compute'; RECEIPT=E/'independent_result_check.json'
DIMS={'7b':4096,'aim':4096,'vjepa2':1664}
PATHS={'7b':ROOT/'graph_pipeline/outputs_v2_7b/embeddings_normed.mmap',
       'aim':ROOT/'graph_pipeline/outputs_v2_aim/embeddings_normed.mmap',
       'vjepa2':ROOT/'graph_pipeline/outputs_v2_vjepa2/embeddings_normed.mmap'}
PROVIDERS=('google','mapillary_pano','mapillary_pano_ch','apple','commons','flickr','mapillary_sequence','mapillary_expansion')
SEASONS=('winter','spring','summer','autumn','unknown')
EXPECTED_PROTOCOL='69eeb4dee6ffcd6f46cc573556ca5c90135362345b0c0831edf57811ea997314'

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def io():
    d={}
    for line in Path('/proc/self/io').read_text().splitlines():
        if ':' in line:
            k,v=line.split(':',1);d[k]=int(v.strip())
    return d

def stratum(x,levels):
    if x is None or x=='':return 'unknown'
    if isinstance(x,(int,np.integer)):
        require(0<=x<len(levels),'stratum code out of range')
        return levels[x]
    return str(x)

def one_unit(bank,uid,ids,targets,source):
    cols=['unit_id','capture_id','provider','season',f'{bank}_row_index']
    t=pq.read_table(U/'contributions.parquet',columns=cols,filters=[('unit_id','=',int(uid))])
    d=t.to_pydict(); n=len(d['capture_id'])
    require(0<n<=50000,f'bounded check view count refused for unit {uid}: {n}')
    require(set(d['unit_id'])=={int(uid)},'contribution filter mismatch')
    rows=np.asarray(d[f'{bank}_row_index'],dtype=np.int64)
    require(np.all((rows>=0)&(rows<16576564)),'bank row out of range')
    # Only source indices listed for this unit are opened.
    order=np.argsort(rows,kind='stable'); raw=np.empty((n,DIMS[bank]),dtype='<f2')
    raw[order]=source[rows[order]]
    a=raw.astype(np.float64)
    caps=np.asarray(d['capture_id'],dtype=np.int64)
    require(np.all(caps[1:]>=caps[:-1]),'capture ordering drift')
    boundaries=np.r_[0,np.flatnonzero(caps[1:]!=caps[:-1])+1,n]
    sums=np.zeros(DIMS[bank],np.float64); q=0.0; strata={}
    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
        v=np.mean(a[lo:hi],axis=0,dtype=np.float64)
        sums+=v;q+=float(v@v)
        ps={(stratum(x,PROVIDERS),stratum(y,SEASONS)) for x,y in zip(d['provider'][lo:hi],d['season'][lo:hi])}
        require(len(ps)==1,'capture stratum inconsistency')
        key=next(iter(ps));item=strata.setdefault(key,[np.zeros(DIMS[bank],np.float64),0,0.0])
        item[0]+=v;item[1]+=1;item[2]+=float(v@v)
    ncap=len(boundaries)-1; target=sums/ncap
    pos=np.searchsorted(ids,uid);require(pos<len(ids) and ids[pos]==uid,'unit ID absent')
    saved=np.asarray(targets[pos],np.float64)
    target_max=float(np.max(np.abs(target-saved)))
    require(np.allclose(target,saved,rtol=1e-11,atol=1e-11),'unit target mismatch')
    um=pq.read_table(C/f'{bank}.unit_moments.parquet',filters=[('unit_id','=',int(uid))]).to_pylist()
    require(len(um)==1 and um[0]['capture_count']==ncap,'unit moments count mismatch')
    um_sum=np.frombuffer(um[0]['vector_sum_f64le'],dtype='<f8')
    require(np.allclose(sums,um_sum,rtol=1e-11,atol=1e-11),'unit vector sum mismatch')
    require(np.isclose(q,um[0]['sum_squared_capture_norm'],rtol=1e-11,atol=1e-10),'unit squared norm mismatch')
    sr=pq.read_table(C/f'{bank}.strata.parquet',filters=[('unit_id','=',int(uid))]).to_pylist()
    require(len(sr)==len(strata),'strata count mismatch')
    stratum_max=0.0
    for row in sr:
        key=(row['provider'],row['season']);require(key in strata,'stratum key mismatch')
        v,c,qq=strata[key]
        require(c==row['capture_count'],'stratum capture count mismatch')
        saved_s=np.frombuffer(row['vector_sum_f64le'],dtype='<f8')
        stratum_max=max(stratum_max,float(np.max(np.abs(v-saved_s))))
        require(np.allclose(v,saved_s,rtol=1e-11,atol=1e-11),'stratum vector sum mismatch')
        require(np.isclose(qq,row['sum_squared_capture_norm'],rtol=1e-11,atol=1e-10),'stratum squared norm mismatch')
    return {'unit_id':int(uid),'views':n,'captures':ncap,'source_rows_read':n,'source_payload_bytes':int(n*DIMS[bank]*2),
            'strata':len(strata),'target_max_abs_difference':target_max,'stratum_sum_max_abs_difference':stratum_max}

def m4_ridge_7b(ids,targets):
    units=pq.read_table(U/'units.parquet',columns=['unit_id','eligible','center_e','center_n','stl_type']).to_pydict()
    keep=np.asarray(units['eligible'],bool)
    all_id=np.asarray(units['unit_id'],np.int64)[keep]
    require(np.array_equal(all_id,ids),'eligible IDs mismatch')
    xy=np.column_stack((np.asarray(units['center_e'],float)[keep],np.asarray(units['center_n'],float)[keep]))/1000.0
    cats=np.asarray(units['stl_type'],np.int64)[keep]
    ft=pq.read_table(U/'folds.parquet',columns=['unit_id','fold','buffer_m','role'],
                     filters=[('fold','=','outer_0'),('buffer_m','=',2000)]).to_pydict()
    role=np.full(len(ids),'',dtype='U24')
    uid=np.asarray(ft['unit_id'],np.int64);where=np.searchsorted(ids,uid)
    good=(where<len(ids))&(ids[np.minimum(where,len(ids)-1)]==uid)
    role[where[good]]=np.asarray(ft['role'],dtype='U24')[good]
    require(np.all(role!=''),'outer0 fold incomplete')
    tr=np.flatnonzero(role=='training');ev=np.flatnonzero(role=='evaluation')
    require(min(len(tr),len(ev))>=100,'outer0 support')
    # Independent farthest-point centers, fixed outer0 seed 0*1000+900+64.
    rng=np.random.default_rng(964);selected=[int(rng.integers(len(tr)))]
    xtr=xy[tr];xev=xy[ev]
    nearest2=np.sum((xtr-xtr[selected[0]])**2,axis=1)
    for _ in range(1,64):
        j=int(np.argmax(nearest2));selected.append(j)
        nearest2=np.minimum(nearest2,np.sum((xtr-xtr[j])**2,axis=1))
    centers=xtr[np.asarray(selected)]
    def squared(x):return np.maximum(0.0,np.sum(x*x,axis=1)[:,None]+np.sum(centers*centers,axis=1)[None,:]-2*x@centers.T)
    dt=squared(xtr);de=squared(xev)
    bandwidth=max(1.0,float(np.median(np.sqrt(np.min(dt,axis=1))))*1.5)
    def soft(d):
        z=np.exp(-d/(2*bandwidth*bandwidth));return z/np.maximum(z.sum(axis=1,keepdims=True),np.finfo(float).tiny)
    levels=np.unique(cats[tr]);cat_tr=(cats[tr,None]==levels[None,:]).astype(np.float64)
    cat_ev=(cats[ev,None]==levels[None,:]).astype(np.float64)
    A=np.column_stack((soft(dt),cat_tr));B=np.column_stack((soft(de),cat_ev))
    mu=A.mean(axis=0);sd=A.std(axis=0);sd[sd<1e-10]=1
    Z=(A-mu)/sd;W=(B-mu)/sd
    unseen=~np.isin(cats[ev],levels);W[unseen,64:]=0.0
    gram=Z.T@Z
    eig=np.linalg.eigvalsh((gram+gram.T)*0.5)
    tol=np.finfo(np.float64).eps*max(A.shape)*max(float(eig[-1]),0)
    retained=eig[eig>tol]
    scores=json.loads((C/'7b.scores.json').read_text())
    selection=next(x for x in scores['two_km']['selections'] if x['outer_fold']==0)
    edf=int(selection['selected_edf']['M4']);require(edf in (8,16),'selected EDF unexpected')
    target=edf-1.0;lo=0.0;hi=max(float(retained[-1]),1.0)
    while float(np.sum(retained/(retained+hi)))>target:hi*=2
    for _ in range(100):
        mid=(lo+hi)/2
        if float(np.sum(retained/(retained+mid)))>target:lo=mid
        else:hi=mid
    lam=(lo+hi)/2
    Y=np.asarray(targets[tr],np.float64);Yev=np.asarray(targets[ev],np.float64)
    ymu=Y.mean(axis=0)
    coef=np.linalg.solve(gram+lam*np.eye(gram.shape[0]),Z.T@(Y-ymu))
    pred=ymu+W@coef
    direct=np.sum((Yev-pred)**2,axis=1,dtype=np.float64)/4096
    et=pq.read_table(C/'7b.unit_errors.parquet',columns=['buffer_m','outer_fold','model','edf','unit_id','native_mse','selected_by_inner'],
                     filters=[('buffer_m','=',2000),('outer_fold','=',0),('model','=','M4'),('edf','=',edf)]).to_pydict()
    require(len(et['unit_id'])==len(ev),'recorded M4 error row count mismatch')
    recorded={int(uid):float(err) for uid,err in zip(et['unit_id'],et['native_mse'])}
    require(all(et['selected_by_inner']),'recorded selected flag mismatch')
    ordered=np.asarray([recorded[int(ids[i])] for i in ev],np.float64)
    delta=np.abs(direct-ordered);absmax=float(delta.max());relmax=float(np.max(delta/np.maximum(1e-12,np.abs(ordered))))
    require(np.allclose(direct,ordered,rtol=1e-7,atol=1e-9),'direct M4 ridge error mismatch')
    return {'bank':'7b','fold':'outer_0','buffer_m':2000,'model':'M4','selected_edf':edf,'rank':int(len(retained)),
            'ridge_lambda':float(lam),'train_units':len(tr),'evaluation_units':len(ev),
            'unit_errors_checked':len(ev),'max_abs_native_mse_difference':absmax,'max_relative_native_mse_difference':relmax,
            'target_values_read_bytes':int((len(tr)+len(ev))*4096*8),'independent_method':'farthest-point centers, Gaussian bases, training-only standardization, Gram normal-equation solve; no production fit/predict calls'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--bank',required=True,choices=DIMS);a=p.parse_args()
    bank=a.bank;start=time.monotonic();cpu=time.process_time();before=io()
    admission=json.loads((E/'feature_admission.json').read_text())
    require(admission['protocol_sha256']==EXPECTED_PROTOCOL,'protocol admission drift')
    complete=C/f'{bank}.complete.json';require(complete.is_file(),f'{bank} completion absent')
    finished=json.loads(complete.read_text())
    require(finished['status']=='complete' and finished['protocol_sha256']==EXPECTED_PROTOCOL,'completion scope drift')
    require(finished['input_sha256']==admission['input_sha256'],'completion input drift')
    require(finished['bank_identity']==admission['bank_identity'][bank],'bank identity binding mismatch')
    units=pq.read_table(U/'units.parquet',columns=['unit_id','eligible']).to_pydict()
    ids=np.asarray(units['unit_id'],np.int64)[np.asarray(units['eligible'],bool)]
    selected=ids[[0,len(ids)//2,len(ids)-1]]
    dim=DIMS[bank];source=np.memmap(PATHS[bank],dtype='<f2',mode='r',shape=(16576564,dim))
    targets=np.load(C/f'{bank}.targets.npy',mmap_mode='r')
    require(targets.shape==(len(ids),dim),'target shape drift')
    checked=[one_unit(bank,int(uid),ids,targets,source) for uid in selected]
    ridge=m4_ridge_7b(ids,targets) if bank=='7b' else None
    after=io()
    row={'bank':bank,'completion_path':str(complete),'completion_sha256':sha(complete),
         'selected_unit_ids':[int(x) for x in selected],'units':checked,'m4_direct_ridge':ridge,
         'source_rows_read_total':sum(x['source_rows_read'] for x in checked),
         'source_payload_bytes_total':sum(x['source_payload_bytes'] for x in checked),
         'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,
         'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         'proc_io_delta':{k:after[k]-before[k] for k in ('rchar','read_bytes','wchar','write_bytes')},
         'no_unlisted_native_source_rows_read':True,'no_production_fit_predict_calls':True}
    aggregate=json.loads(RECEIPT.read_text()) if RECEIPT.is_file() else {'schema':'step5_independent_result_check/1','protocol_sha256':EXPECTED_PROTOCOL,'checks':{}}
    require(aggregate['protocol_sha256']==EXPECTED_PROTOCOL,'review receipt protocol drift')
    aggregate['checks'][bank]=row
    aggregate['script_sha256']=sha(Path(__file__))
    RECEIPT.write_text(json.dumps(aggregate,sort_keys=True,indent=2)+'\n')
    print(json.dumps(row,sort_keys=True))
if __name__=='__main__':main()
