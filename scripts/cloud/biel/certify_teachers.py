"""Bounded migration comparison and timed extraction; never a production launcher."""
import argparse,json,os,time,resource,copy
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from common import sha,save_json
from teacher_batches import read_image,checkpoint_batch
from teacher_core import dequantize,reduce_attention


def numeric(a,b,atol=1e-4,rtol=5e-3,exact=False):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape:return dict(pass_=False,reason='shape',shapes=[list(a.shape),list(b.shape)])
    patterns=np.array_equal(np.isnan(a),np.isnan(b)) and np.array_equal(np.isposinf(a),np.isposinf(b)) and np.array_equal(np.isneginf(a),np.isneginf(b))
    use=np.isfinite(a)&np.isfinite(b);x=a[use].astype(float);y=b[use].astype(float)
    err=np.abs(x-y);bad=err>(0 if exact else atol+rtol*np.abs(x))
    return dict(pass_=bool(patterns and not bad.any()),same_missingness=patterns,compared=int(len(x)),bad=int(bad.sum()),max_abs=float(err.max(initial=0)),rms=float(np.sqrt(np.mean(err**2))) if len(x) else None)


def vectors(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape:return dict(pass_=False,reason='shape')
    if not np.isfinite(a).all() or not np.isfinite(b).all():return dict(pass_=False,reason='nonfinite')
    a=a.reshape(-1,a.shape[-1]);b=b.reshape(a.shape)
    na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
    nonzero=(na>0)&(nb>0);zero=np.array_equal(na==0,nb==0)
    co=(a[nonzero]*b[nonzero]).sum(1)/(na[nonzero]*nb[nonzero])
    nr=np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)
    return dict(pass_=bool(zero and nr<=.01 and co.min(initial=1)>=.999),normalized_rms=float(nr),min_cosine=float(co.min(initial=1)),same_zero_support=zero)


def align_parts(reference,current):
    out=copy.deepcopy(current);perms=[];ok=True;agreements=[]
    for r,c in zip(reference['labels'],current['labels']):
        r=r.astype(int);c=c.astype(int);valid=(r!=255)&(c!=255)
        counts=np.zeros((8,8),int);np.add.at(counts,(r[valid],c[valid]),1)
        ri,ci=linear_sum_assignment(-counts);perm=ci[np.argsort(ri)];perms.append(perm)
        inv=np.argsort(perm);mapped=np.full_like(c,255);use=c!=255;mapped[use]=inv[c[use]]
        agreement=float(np.mean(mapped==r));agreements.append(agreement);ok &= agreement==1
    # Keys with a part axis, and directed pair axes, keep their orientation.
    for key,v in current.items():
        if not isinstance(v,np.ndarray) or v.shape[:1]!=(4,):continue
        if key in ('pp','pp_sd'):
            out[key]=np.stack([v[i][p][:,p] for i,p in enumerate(perms)])
        elif key=='pp_heads':out[key]=np.stack([v[i][:,p][:,:,p] for i,p in enumerate(perms)])
        elif key in ('cls_part_heads','nonE_heads','removed_prefix_heads'):
            out[key]=np.stack([v[i][:,p] for i,p in enumerate(perms)])
        elif key.startswith(('node_','part_')) or key=='counts':
            out[key]=np.stack([v[i][p] for i,p in enumerate(perms)])
    return out,dict(pass_=bool(ok),patch_agreement=agreements,permutations=[p.tolist() for p in perms])


def compare(reference,current,historical=False):
    checks={}
    if not historical:
        checks['identity']=dict(pass_=reference['observation_id']==current['observation_id'] and reference['pixel_sha256']==current['pixel_sha256'])
        checks['status']=dict(pass_=reference['status']==current['status'])
        if reference['status']!=current['status']:return dict(pass_=False,checks=checks)
    if 'labels' in reference and 'labels' in current:
        current,checks['partition']=align_parts(reference,current)
    used=set()
    for q,s in [('al_q','al_s'),('part_al_q','part_al_s'),('part_raw_q','part_raw_s')]:
        if q in reference and q in current:
            checks[q+'_dequantized']=vectors(dequantize(reference[q],reference[s]),dequantize(current[q],current[s]));used|={q,s}
    for key,ref in reference.items():
        if not isinstance(ref,np.ndarray) or key in used or key=='labels':continue
        if key not in current:checks[key]=dict(pass_=False,reason='missing_field');continue
        if key in ('global_al','cls_raw'):checks[key]=vectors(ref,current[key]);continue
        if historical and key=='support33' and ref.dtype==np.uint8:
            checks[key]=numeric(ref,np.round(np.clip(current[key],0,1)*255).astype(np.uint8),exact=True);continue
        att=key.startswith(('pp','cls_part','nonE','removed_prefix','cls_removed'))
        checks[key]=numeric(ref,current[key],atol=1e-4,rtol=1e-3 if att else 5e-3,exact=ref.dtype.kind in 'biu')
    return dict(pass_=all(c['pass_'] for c in checks.values()),checks=checks)


def decode_checkpoint(out,rec):
    # Find by receipt hash dependency order, not arbitrary filesystem order.
    from common import digest
    with np.load(out/(digest(rec['dependencies']['observations'])+'.npz')) as z:
        rows=[]
        for i,meta in enumerate(rec['rows']):
            row=dict(meta);row.update({k.split('/',1)[1]:z[k] for k in z.files if k.startswith(f'{i}/')});rows.append(row)
    return rows


def run_panel(engine,root,rows,out,binding,batch,deadline):
    out.mkdir(parents=True,exist_ok=True);recs=[];started=time.monotonic()
    for i in range(0,len(rows),batch):
        if time.time()>deadline:raise TimeoutError('certification wall-clock deadline')
        rec=checkpoint_batch(engine,root,rows[i:i+batch],out,binding);recs.append(rec)
        print(f'{out.name}: {min(i+batch,len(rows))}/{len(rows)}',flush=True)
    engine.torch.cuda.synchronize()
    return recs,time.monotonic()-started


def dense_check(engine,images,results):
    """Independent dense real-Q/K arithmetic, bounded to one photograph at a time."""
    torch=engine.torch;report=[]
    for image,result in zip(images,results):
        if result['status']!='measured':continue
        fw=engine.tower.forward(torch.from_numpy(image[None]),check=True);items={}
        for li,L in enumerate((6,12,18,24)):
            labels=result['labels'][li].astype(int);labels[labels==255]=-1;q,k=fw['qk'][L];scale=engine.tower.scale[L-1]
            with engine.CP.moge_precision(torch,engine.device),torch.no_grad():
                actual=reduce_attention(q[0],k[0],scale,labels)
                A=engine.CP.attention_from_qk(q[0],k[0],scale).cpu().numpy().astype(np.float64)
            patch=A[:,:,5:];conditional=patch/patch.sum(-1,keepdims=True)
            pp=np.zeros((A.shape[0],8,8));non=np.zeros((A.shape[0],8));rem=np.zeros((A.shape[0],8,2));cls=np.zeros((A.shape[0],8));counts=np.zeros(8)
            for p in range(8):
                ix=np.flatnonzero(labels==p);counts[p]=len(ix);cls[:,p]=conditional[:,0,ix].sum(-1)
                if not len(ix):continue
                queries=conditional[:,5+ix,:]
                for dest in range(8):pp[:,p,dest]=queries[:,:,labels==dest].sum(-1).mean(-1)
                non[:,p]=queries[:,:,labels<0].sum(-1).mean(-1)
                rem[:,p,0]=A[:,5+ix,0].mean(-1);rem[:,p,1]=A[:,5+ix,1:5].sum(-1).mean(-1)
            expected=dict(pp_heads=pp,pp=pp.mean(0),pp_sd=pp.std(0),nonE_heads=non,removed_prefix_heads=rem,cls_part_heads=cls,counts=counts,cls_removed_heads=np.stack([A[:,0,0],A[:,0,1:5].sum(-1)],-1))
            items[str(L)]={key:numeric(val,actual[key].cpu().numpy(),2e-6,2e-5) for key,val in expected.items()}
            del A,fw['qk'][L]
        report.append(dict(observation_id=result['observation_id'],layers=items))
        if len(report)==4:break
    return dict(pass_=len(report)==4 and all(x['pass_'] for r in report for layer in r['layers'].values() for x in layer.values()),rows=report)


def main(a):
    if not os.environ.get('RUNPOD_POD_ID'):raise ValueError('Runpod only')
    a.out.mkdir(parents=True,exist_ok=True)
    start=time.time();deadline=start+a.max_seconds
    fixtures=json.loads((a.fixtures/'fixtures.json').read_text())
    for name,h in fixtures['files'].items():
        if sha(a.fixtures/name)!=h:raise ValueError('changed fixture '+name)
    if fixtures['images_sha256']!=sha(a.images/'images.json'):raise ValueError('wrong image generation')
    frames={name:pd.read_parquet(a.fixtures/(name+'.parquet')) for name in ('parity','natural','balanced')}
    if len(frames['parity'])>64 or sum(len(frames[n]) for n in ('natural','balanced'))!=1024:raise ValueError('scope exceeded')
    binding=dict(fixtures_sha256=sha(a.fixtures/'fixtures.json'),assets_sha256=sha(a.assets/'assets.json'),code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},moge_batch=1,workers=4)
    save_json(a.out/'binding.json',binding)
    from teacher_engine import load_assets
    import torch
    torch.cuda.reset_peak_memory_stats();t=time.monotonic();engine=load_assets(a.assets,moge_batch=1,cpu_workers=4);startup=time.monotonic()-t
    try:
        rows=frames['parity'].to_dict('records');comparisons={};outputs={}
        for batch in (1,8,16):
            folder=a.out/f'parity-b{batch}';recs,seconds=run_panel(engine,a.images,rows,folder,dict(binding,batch=batch),batch,deadline)
            outputs[batch]=[r for c in recs for r in decode_checkpoint(folder,c)]
            if batch!=1:
                comparisons[str(batch)]=[dict(observation_id=r['observation_id'],**compare(r,c)) for r,c in zip(outputs[1],outputs[batch])]
        native=[]
        with np.load(a.fixtures/'references.npz') as refs:
            for i in range(fixtures['native_count']):
                ref={}
                rename={'al_q':'part_al_q','al_s':'part_al_s','raw_q':'part_raw_q','raw_s':'part_raw_s','cls_part':'cls_part_heads','cnt':'counts','cls_removed':'cls_removed_heads','patch_removed':'removed_prefix_heads'}
                for k in refs.files:
                    if k.startswith(f'{i}/scene/'):
                        name=k.split('/')[-1]
                        if name=='nonE_share':continue
                        ref[rename.get(name,name)]=refs[k]
                for key in ('al_q','al_s','cls_raw','support33'):ref[key]=refs[f'{i}/token/{key}']
                ref['global_al']=refs[f'{i}/token/glob']
                r=compare(ref,outputs[1][i],historical=True)
                cur,_=align_parts(ref,outputs[1][i]);r['checks']['nonE_mean']=numeric(refs[f'{i}/scene/nonE_share'],cur['nonE_heads'].mean(1),1e-4,1e-3);r['pass_'] &= r['checks']['nonE_mean']['pass_']
                native.append(dict(observation_id=rows[i]['observation_id'],**r))
        oracle=dense_check(engine,[read_image(a.images,r) for r in rows[:8]],outputs[1][:8])
        parity=dict(status='passed' if all(x['pass_'] for x in native) and all(x['pass_'] for arm in comparisons.values() for x in arm) and oracle['pass_'] else 'failed',historical=native,batch=comparisons,dense_attention=oracle)
        save_json(a.out/'parity.json',parity)
        # Paired timing: AB then BA on two fixed halves; no resumptions counted.
        tune=frames['balanced'].head(128).to_dict('records');timings={8:[],16:[]}
        for half,order in enumerate(((8,16),(16,8))):
            for batch in order:
                dest=a.out/f'tune-h{half}-b{batch}'
                if dest.exists():raise ValueError('timing cannot reuse checkpoints')
                _,secs=run_panel(engine,a.images,tune[half*64:(half+1)*64],dest,dict(binding,batch=batch),batch,deadline);timings[batch].append(secs)
        allowed=[b for b in (8,16) if all(x['pass_'] for x in comparisons[str(b)])]
        batch=min(allowed,key=lambda b:sum(timings[b])) if allowed else 8
        save_json(a.out/'tuning.json',dict(seconds=timings,passing_batches=allowed,chosen_batch=batch,diagnostic_only=not allowed))
        panels={}
        for name in ('natural','balanced'):
            dest=a.out/f'benchmark-{name}'
            if dest.exists():raise ValueError('timing cannot reuse checkpoints')
            torch.cuda.reset_peak_memory_stats();r=frames[name].to_dict('records')
            recs,secs=run_panel(engine,a.images,r,dest,dict(binding,batch=batch),batch,deadline)
            elapsed=[c['seconds'] for c in recs];total_bytes=sum(c['bytes'] for c in recs)
            panels[name]=dict(observations=len(r),batch=batch,seconds=secs,images_per_second=len(r)/secs,bytes=total_bytes,measured=sum(x['status']=='measured' for c in recs for x in c['rows']),excluded=sum(x['status']=='mask_excluded' for c in recs for x in c['rows']),batch_seconds=elapsed,max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),process_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,composition=frames[name].groupby(['generation','source']).size().reset_index(name='count').to_dict('records'))
            save_json(a.out/f'benchmark_{name}.json',panels[name])
        n=panels['natural'];times=np.array(n['batch_seconds']);blocks=[times[i:i+4].sum() for i in range(0,len(times),4)]
        rng=np.random.default_rng(20261005);samples=rng.choice(blocks,(2000,len(blocks)),replace=True).sum(1)
        hours=(samples/n['observations']*445563+startup)/3600
        save_json(a.out/'summary.json',dict(status='bounded_certification_completed',parity_status=parity['status'],startup_seconds=startup,panels=panels,projection=dict(renditions=445563,extraction_hours=(n['seconds']/n['observations']*445563+startup)/3600,timing_block_bootstrap_hours=np.quantile(hours,[.025,.975]).tolist(),output_bytes=n['bytes']/n['observations']*445563,scope='teacher extraction/checkpoints only; not assembly, training, failures or representative scientific confidence'),elapsed_seconds=time.time()-start,production_extraction='not_run',training='not_run',human_validation='not_run'))
    finally:engine.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for name in ('images','assets','fixtures','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=1800);a=p.parse_args()
    if not 1<=a.max_seconds<=2100:p.error('bounded to 35 minutes')
    main(a)
