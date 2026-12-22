#!/usr/bin/env python3
"""National geographic dispersion of direct, same-format visual analogues."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from direct_recurrence_20261013 import PLAN, ROOT, read, write, sha, log, hashed

OUT=Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013')
RADII=np.array([1000.,5000.,20000.,50000.,100000.])
KS=(16,32,64)
REG=ROOT/'v2/visual_analogue_dispersion_registration_20261013.md'

class NativeIndex:
    """Full-coordinate search; filtering precedes selection, refinement is float64."""
    def __init__(self, x, metadata, device='cuda', batch=512):
        import torch
        self.torch=torch; self.device=device; self.batch=batch
        torch.backends.cuda.matmul.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        self.x=np.asarray(x,np.float32); self.meta=metadata.reset_index(drop=True)
        self.strata={}
        for views in sorted(self.meta.n_supported_views.unique()):
            rows=np.flatnonzero(self.meta.n_supported_views.to_numpy()==views)
            xx=torch.as_tensor(self.x[rows],device=device)
            # Norms calculated in float64, then rounded only for screening.
            norm=(xx.double()**2).sum(1)
            self.strata[int(views)]={'x':xx, 'norm':norm.float(),
                'id':torch.as_tensor(self.meta.capture_id.to_numpy()[rows],device=device),
                'group':torch.as_tensor(self.meta.group_id.to_numpy()[rows],device=device),
                'rows':torch.as_tensor(rows,device=device),
                'mean':self.x[rows].astype(np.float64).mean(0),
                'mean_norm':float(norm.mean().cpu())}

    def search(self,qx,qids,qgroups,qviews,k=64):
        """Returns bank row indices and exact selected squared distances, [Q,K]."""
        torch=self.torch
        indices=np.full((len(qx),k),-1,np.int64); distances=np.full((len(qx),k),np.inf)
        with torch.inference_mode():
            for views in np.unique(qviews):
                s=self.strata.get(int(views))
                if s is None:continue
                selected=np.flatnonzero(qviews==views)
                take=min(k+32,len(s['x']))
                for start in range(0,len(selected),self.batch):
                    rr=selected[start:start+self.batch]
                    q=torch.as_tensor(np.asarray(qx[rr],np.float32),device=self.device)
                    ids=torch.as_tensor(np.asarray(qids)[rr],device=self.device)
                    groups=torch.as_tensor(np.asarray(qgroups)[rr],device=self.device)
                    norms=(q.double()**2).sum(1).float()
                    ds=torch.addmm(norms[:,None]+s['norm'][None,:],q,s['x'].T,beta=1,alpha=-2)
                    bad=(ids[:,None]==s['id'][None,:]) | ((groups[:,None]>=0)&(groups[:,None]==s['group'][None,:]))
                    ds.masked_fill_(bad,float('inf'))
                    screened,ii=torch.topk(ds,take,dim=1,largest=False,sorted=True)
                    del ds,bad
                    # Bound temporary gathered vectors; retain exact candidate distances.
                    exact=torch.empty(screened.shape,dtype=torch.float64,device=self.device)
                    for offset in range(0,len(rr),64):
                        jj=ii[offset:offset+64]
                        dx=s['x'][jj].double()-q[offset:offset+64,None,:].double()
                        exact[offset:offset+64]=(dx*dx).sum(2)
                    exact.masked_fill_(~torch.isfinite(screened),float('inf'))
                    dd,order=torch.topk(exact,min(k,take),dim=1,largest=False,sorted=True)
                    chosen=torch.gather(ii,1,order)
                    rows=s['rows'][chosen]; rows=rows.masked_fill(~torch.isfinite(dd),-1)
                    indices[rr,:len(dd[0])]=rows.cpu().numpy()
                    distances[rr,:len(dd[0])]=dd.cpu().numpy()
        return indices,distances

    def random_distance(self,qx,qviews):
        out=np.full(len(qx),np.nan)
        for views in np.unique(qviews):
            s=self.strata.get(int(views)); rr=np.flatnonzero(qviews==views)
            if s is None:continue
            q=np.asarray(qx[rr],np.float64)
            out[rr]=(q*q).sum(1)+s['mean_norm']-2*q@s['mean']
        return np.maximum(out,0)

def summarize(indices,d2,reference,random_d2):
    """Group-balanced geographic dispersion; missing/insufficient matches stay NaN."""
    n=len(indices); result={}
    safe=np.maximum(indices,0)
    ids=reference.capture_id.to_numpy()[safe]
    groups=reference.group_id.to_numpy()[safe]
    keys=np.where(groups>=0,groups,-ids-1)
    e=reference.capture_e.to_numpy()[safe]; nn=reference.capture_n.to_numpy()[safe]
    geo=np.hypot(e[:,:,None]-e[:,None,:],nn[:,:,None]-nn[:,None,:])
    support=reference.support_fraction.to_numpy()[safe]
    curves=[]
    for k in KS:
        good=(indices[:,:k]>=0).all(1)&np.isfinite(d2[:,:k]).all(1)&np.isfinite(random_d2)&(random_d2>0)
        same=keys[:,:k,None]==keys[:,None,:k]
        count=same.sum(2)
        w=1./count; p=w/w.sum(1,keepdims=True)
        pair=p[:,:,None]*p[:,None,:]
        curve=np.stack([(pair*(geo[:,:k,:k]>r)).sum((1,2)) for r in RADII],axis=1)
        curve[~good]=np.nan;curves.append(curve)
        if k!=32:continue
        result['supported']=good
        for j,r in enumerate(RADII):result[f'dispersion_gt_{int(r/1000)}_km']=curve[:,j]
        result['mean_pair_distance_km']=(pair*geo[:,:k,:k]).sum((1,2))/1000
        mean_d2=(p*d2[:,:k]).sum(1)
        result['mean_match_distance']=(p*np.sqrt(d2[:,:k])).sum(1)
        result['match_gain']=np.clip(1-np.divide(mean_d2,random_d2,out=np.full(n,np.nan),where=np.isfinite(random_d2)&(random_d2>0)),0,1)
        result['reference_support_fraction']=(p*support[:,:k]).sum(1)
        result['effective_groups']=w.sum(1)
        result['effective_matches']=1/(p*p).sum(1)
        result['known_group_fraction']=(p*(groups[:,:k]>=0)).sum(1)
        result['closest_id']=np.where(good,ids[:,0],-1)
        result['closest_distance']=np.sqrt(d2[:,0])
        for key in list(result):
            if key not in ('supported','closest_id'):result[key][~good]=np.nan
    result['k16_dispersion_gt_20_km']=curves[0][:,2]
    result['k64_dispersion_gt_20_km']=curves[2][:,2]
    result['k_sensitivity']=np.maximum(abs(curves[0][:,2]-curves[1][:,2]),abs(curves[2][:,2]-curves[1][:,2]))
    return result

def checked_source(s):
    for key in ('mean','shard'):
        st=Path(s[key]).stat();identity=s[key+'_identity']
        if st.st_size!=identity['bytes'] or st.st_mtime_ns!=identity['mtime_ns']:raise ValueError('Source changed: '+s[key])
    with np.load(s['shard']) as z:ids=z['capture_id']
    x=np.load(s['mean'],mmap_mode='r')
    if x.shape!=(len(ids),2112) or np.any(np.diff(ids)<=0):raise ValueError('Bad source shape/identity')
    return ids,x

def benchmark(out,batch=512):
    import torch
    out.mkdir(parents=True,exist_ok=True);b=read(PLAN)['binding']
    _,x=checked_source(b['shards'][0]);q=np.asarray(x[:batch]); pool=np.asarray(x[batch:])
    records=[]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    for n in (8192,65536,262144):
        xx=np.tile(pool,(int(np.ceil(n/len(pool))),1))[:n]
        ref=pd.DataFrame(dict(capture_id=np.arange(n)+100000000,group_id=np.full(n,-1),n_supported_views=np.ones(n,dtype=np.int8)))
        idx=NativeIndex(xx,ref,batch=batch)
        ids=np.arange(batch);g=np.full(batch,-1);views=np.ones(batch)
        idx.search(q[:8],ids[:8],g[:8],views[:8]);torch.cuda.synchronize()
        t=time.monotonic()
        for _ in range(3):idx.search(q,ids,g,views)
        torch.cuda.synchronize();sec=time.monotonic()-t
        rec=dict(reference_count=n,queries=3*batch,seconds=sec,captures_per_second=3*batch/sec,
                 naive_national_minutes=9570939/(3*batch/sec)/60,
                 note='Timing only: replicated original profiles simulate bank size; all-full-bank estimate ignores format splitting and I/O.')
        records.append(rec);log('benchmark',**rec)
        del idx,xx;torch.cuda.empty_cache()
    write(out/'BENCHMARK.json',dict(gpu=torch.cuda.get_device_name(),batch=batch,records=records))

def load_prepared(out):
    prep=out/'prepared';receipt=read(prep/'PREPARED.json')
    if not receipt.get('complete'):raise ValueError('Reference preparation incomplete')
    for artifact in receipt['artifacts'].values():
        p=Path(artifact['path']);st=p.stat()
        if st.st_size!=artifact['bytes'] or st.st_mtime_ns!=artifact['mtime_ns'] or sha(p)!=artifact['sha256']:raise ValueError('Prepared input changed')
    meta=pd.read_parquet(prep/'metadata.parquet').set_index('capture_id',drop=False)
    plan=read(PLAN)['binding']
    extra=pd.read_parquet(plan['metadata'],columns=['capture_id','independent_support_eligible']).set_index('capture_id')
    meta=meta.join(extra,validate='one_to_one')
    if meta.independent_support_eligible.isna().any():raise ValueError('Missing acquisition metadata')
    ref=pd.read_parquet(prep/'reference.parquet');x=np.load(prep/'profiles.npy',mmap_mode='r')
    if len(ref)!=len(x) or x.shape[1]!=2112:raise ValueError('Bad reference alignment')
    return receipt,meta,ref,x

def panel(out,batch=512):
    prep,meta,ref,x=load_prepared(out)
    source=Path('/media/jubooz/DISK_4/direct_recurrence_20261013')
    qm=pd.read_parquet(source/'queries.parquet');qx=np.load(source/'queries.npy')
    qm=meta.loc[qm.capture_id].reset_index(drop=True)
    ix=NativeIndex(x,ref,batch=batch)
    ids,dd=ix.search(qx,qm.capture_id.to_numpy(),qm.group_id.to_numpy(),qm.n_supported_views.to_numpy())
    rd=ix.random_distance(qx,qm.n_supported_views.to_numpy())
    scores=summarize(ids,dd,ref,rd);frame=qm.copy()
    for k,v in scores.items():frame[k]=v
    frame.to_parquet(out/'PANEL.parquet',index=False)
    np.savez_compressed(out/'PANEL_MATCHES.npz',query_id=qm.capture_id.to_numpy(),reference_row=ids,distance_squared=dd,random_distance_squared=rd)
    del ix
    halves=[]
    for half in (0,1):
        rr=np.flatnonzero((hashed(ref.capture_id.to_numpy() ^ np.int64(173))&1)==half)
        hh=ref.iloc[rr].reset_index(drop=True);hi=NativeIndex(x[rr],hh,batch=batch)
        ii,ds=hi.search(qx,qm.capture_id.to_numpy(),qm.group_id.to_numpy(),qm.n_supported_views.to_numpy())
        sc=summarize(ii,ds,hh,hi.random_distance(qx,qm.n_supported_views.to_numpy()))
        halves.append(sc['dispersion_gt_20_km']);del hi
    from scipy.stats import spearmanr
    h=frame.dispersion_gt_20_km.to_numpy()
    result=dict(queries=len(frame),reference_count=len(ref),preparation_sha256=sha(out/'prepared/PREPARED.json'),
                k_sensitivity_quantiles=np.nanquantile(frame.k_sensitivity,[0,.5,.9,1]),
                reference_half_rank_correlation=float(spearmanr(halves[0],halves[1]).statistic),
                reference_half_absolute_gap_quantiles=np.nanquantile(abs(halves[0]-halves[1]),[.5,.9,1]),
                full_half_rank_correlations=[float(spearmanr(h,a).statistic) for a in halves],
                full_half_absolute_gaps=[np.nanquantile(abs(h-a),[.5,.9,1]) for a in halves],
                quantiles={k:np.nanquantile(frame[k],[0,.05,.25,.5,.75,.95,1]) for k in ['dispersion_gt_20_km','mean_pair_distance_km','match_gain','effective_groups','support_fraction']})
    write(out/'PANEL.json',result);log('panel',**result)

def run(out,batch=512,max_shards=None):
    prep,meta,ref,x=load_prepared(out);plan=read(PLAN);b=plan['binding']
    identity=dict(metric_id='visual-analogue-dispersion-v1',model=b['model'],axes=2112,
        plan_sha256=sha(PLAN),preparation_sha256=sha(out/'prepared/PREPARED.json'),
        source_sha256=sha(__file__),registration_sha256=sha(REG),ks=KS,radii_m=RADII.tolist(),
        default_k=32,default_radius_km=20,reference_count=len(ref),batch=batch)
    if (out/'INPUTS.json').exists() and read(out/'INPUTS.json')!=json.loads(json.dumps(identity)):raise ValueError('Run binding changed')
    write(out/'INPUTS.json',identity);ih=sha(out/'INPUTS.json')
    ix=NativeIndex(x,ref,batch=batch);parts=out/'parts';parts.mkdir(exist_ok=True)
    start=time.monotonic()
    for si,s in enumerate(b['shards'][:max_shards]):
        p=parts/f'{si:03d}.parquet';rec=parts/f'{si:03d}.json'
        if rec.exists():
            r=read(rec)
            if r['identity_hash']!=ih or sha(p)!=r['sha256'] or sha(parts/r['matches_file'])!=r['matches_sha256']:raise ValueError('Part identity changed')
            continue
        t=time.monotonic();ids,qx=checked_source(s);qm=meta.loc[ids].reset_index(drop=True)
        ii=np.full((len(ids),64),-1,np.int32);dd=np.full((len(ids),64),np.inf)
        inside=qm.inside_swiss.to_numpy();rows=np.flatnonzero(inside)
        results=[]
        for offset in range(0,len(rows),batch):
            rr=rows[offset:offset+batch];mm=qm.iloc[rr];xx=np.asarray(qx[rr])
            if not np.isfinite(xx).all():raise ValueError('Nonfinite profile')
            nn,ds=ix.search(xx,mm.capture_id.to_numpy(),mm.group_id.to_numpy(),mm.n_supported_views.to_numpy())
            ii[rr]=nn;dd[rr]=ds
            vals=summarize(nn,ds,ref,ix.random_distance(xx,mm.n_supported_views.to_numpy()))
            results.append(pd.DataFrame(vals,index=rr))
        values=pd.concat(results).reindex(np.arange(len(qm)))
        values['supported']=values.supported.fillna(False).astype(bool)
        values['closest_id']=values.closest_id.fillna(-1).astype(np.int64)
        frame=pd.concat([qm,values],axis=1)
        if frame.columns.duplicated().any():raise ValueError('Duplicate result columns')
        good=frame.supported.to_numpy();curves=frame.loc[good,[f'dispersion_gt_{r}_km' for r in (1,5,20,50,100)]].to_numpy()
        if not np.isfinite(curves).all() or np.any(curves<0) or np.any(curves>1+1e-12) or np.any(np.diff(curves,axis=1)>1e-12):raise ValueError('Invalid dispersion')
        tmp=p.with_suffix('.tmp');frame.to_parquet(tmp,index=False);tmp.replace(p)
        mp=parts/f'{si:03d}_matches.npz'
        with mp.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,capture_id=ids,reference_row=ii,distance_squared=dd.astype(np.float32))
        mp.with_suffix('.tmp').replace(mp)
        record=dict(file=str(p.relative_to(out)),sha256=sha(p),rows=len(ids),inside=int(inside.sum()),supported=int(good.sum()),identity_hash=ih,
             source_mean_sha256=s['mean_sha256'],source_shard_sha256=s['shard_sha256'],matches_file=mp.name,matches_sha256=sha(mp),seconds=time.monotonic()-t)
        write(rec,record);log('shard',shard=si+1,total=256,elapsed_s=time.monotonic()-start,**record)
    if max_shards is None:
        files=[read(parts/f'{si:03d}.json') for si in range(len(b['shards']))]
        if sum(f['rows'] for f in files)!=b['observed_captures']:raise ValueError('Incomplete corpus')
        write(out/'NATIONAL.json',dict(complete=True,schema='visual-analogue-dispersion-national-v1',metric_id=identity['metric_id'],model=b['model'],axes=2112,
            captures=sum(f['rows'] for f in files),inside_count=sum(f['inside'] for f in files),supported=sum(f['supported'] for f in files),reference_count=len(ref),
            identity_hash=ih,config=identity,files=files,compute_seconds=sum(f['seconds'] for f in files),
            measurement='Group-balanced geographic dispersion of the 32 nearest same-format full-profile visual analogues; heuristic, not geographic posterior.',
            reference_sampling=prep.get('config',{})))
        log('complete',captures=b['observed_captures'],seconds=time.monotonic()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);p.add_argument('--batch',type=int,default=512)
    p.add_argument('--mode',choices=['benchmark','panel','run'],required=True);p.add_argument('--max-shards',type=int);p.add_argument('--threads',type=int,default=8)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(a.threads)
    with threadpool_limits(limits=a.threads):
        if a.mode=='benchmark':benchmark(a.output,a.batch)
        elif a.mode=='panel':panel(a.output,a.batch)
        else:run(a.output,a.batch,a.max_shards)
if __name__=='__main__':main()
