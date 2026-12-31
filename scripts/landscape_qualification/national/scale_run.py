#!/usr/bin/env python3
"""Finite, resumable full-precision Task13 capture-mean pass; explicit admission."""
from __future__ import annotations
import argparse, hashlib, io, json, os, resource, time
from pathlib import Path
import numpy as np

ROOT = Path('/home/jubooz/landscape_signatures')
E = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231')
WORK = Path('/media/jubooz/DISK_1/landscape_step13_work_20261231')
PLAN = Path('/media/jubooz/DISK_4/multilevel_regions_20261009/PLAN.json')
C2 = E.parent/'C2/hq_actual_transform_qualification.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
    return h.hexdigest()

def dirsync(path):
    fd=os.open(path,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def savej(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    dirsync(path.parent)

def savez(path,**arrays):
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    dirsync(path.parent)

def log(event,**kwargs):
    print(json.dumps({'event':event,'unix':time.time(),**kwargs}),flush=True)

def batch_moments(values, labels):
    """Two-pass centered FP64 moments; deterministic sorted integer labels."""
    assert values.dtype==np.float64 and np.isfinite(values).all()
    order=np.argsort(labels,kind='stable');x=values[order];s=labels[order]
    starts=np.r_[0,np.flatnonzero(np.diff(s))+1]
    counts=np.diff(np.r_[starts,len(s)]).astype(np.int64)
    means=np.add.reduceat(x,starts,axis=0)/counts[:,None]
    x-=np.repeat(means,counts,axis=0)
    np.square(x,out=x)
    m2=np.add.reduceat(x,starts,axis=0)
    return s[starts],counts,means,m2

def merged(n0,m0,v0,n1,m1,v1):
    n=n0+n1;delta=m1-m0
    mean=m0+delta*(n1/n)[...,None]
    m2=v0+v1+delta*delta*(n0*n1/n)[...,None]
    return n,mean,m2

def apply_journal(work,means,m2,counts):
    with np.load(work/'postimage.npz') as z:
        g=z['groups'];means[g]=z['mean'];m2[g]=z['m2'];counts[g]=z['n']
        state={'next_shard':int(z['next_shard']),'global_n':int(z['global_n']),
               'global_mean':z['global_mean'].tolist(),'global_m2':z['global_m2'].tolist(),
               'updated_unix':time.time()}
    for a,p in [(means,work/'mean.npy'),(m2,work/'m2.npy'),(counts,work/'n.npy')]:
        a.flush()
        with p.open('rb') as f:os.fsync(f.fileno())
    savej(work/'progress.json',state)
    (work/'postimage.npz').unlink()
    dirsync(work)
    return state

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stop-after',type=int,default=2)
    ap.add_argument('--full-admission',type=Path);args=ap.parse_args()
    t0=time.time();WORK.mkdir(parents=True,exist_ok=True);(E/'run').mkdir(exist_ok=True)
    pop=json.loads((E/'population/admitted_population.json').read_text())
    assert pop['feature_access_admitted'] is True
    if args.stop_after>2:
        assert args.full_admission and json.loads(args.full_admission.read_text())['admitted'] is True
    roster_path=E/'population/eligible.npz'
    roster_sha=sha(roster_path)
    # The receipt must explicitly bind this exact roster, however its inventory is structured.
    assert roster_sha==pop['eligible']['sha256'], 'Roster digest differs from admission'
    r=dict(np.load(roster_path));ids=r['capture_id']
    assert len(ids)>0 and np.all(np.diff(ids)>0)
    keys=((r['cell_row'].astype(np.int64)*702+r['cell_col'])*8+r['source_code'])*100000000+r['block_id']
    unique,inverse,expected=np.unique(keys,return_inverse=True,return_counts=True)
    assert np.all(r['mean_shard']==ids%256)
    receipt=json.loads(PLAN.read_text());entries=receipt['identity']['native_mean_receipts']
    assert receipt['identity']['capture_count']==9570939 and len(entries)==256
    c2=json.loads(C2.read_text());axes_path=Path(c2['file_binding']['path'])
    assert receipt['identity']['model']==c2['transform_binding']['model_id']
    assert receipt['identity']['model']=='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
    assert sha(axes_path)==c2['file_binding']['full_sha256']
    with np.load(axes_path) as z:V=z['scene_V'];offset=z['scene_mean']
    assert V.shape==(2112,2112) and V.dtype==np.float64 and offset.shape==(2112,)
    binding={'roster_sha256':roster_sha,'plan_sha256':sha(PLAN),'axes_sha256':c2['file_binding']['full_sha256'],
             'protocol_sha256':sha(ROOT/'v2/step13_scale_variation_protocol_20261231.md'),
             'model':receipt['identity']['model'],'rows':len(ids),'groups':len(unique),'source':str(__file__),
             'source_script_sha256':sha(__file__)}
    if (WORK/'binding.json').exists():assert json.loads((WORK/'binding.json').read_text())==binding
    else:savej(WORK/'binding.json',binding)
    if not (WORK/'allocated.json').exists():
        assert not (WORK/'progress.json').exists() and not (WORK/'postimage.npz').exists()
        savez(WORK/'groups.npz',key=unique,expected_n=expected)
        for name,shape,dtype in [('mean',(len(unique),2112),np.float64),('m2',(len(unique),2112),np.float64),('n',(len(unique),),np.int64)]:
            a=np.lib.format.open_memmap(WORK/f'{name}.npy',mode='w+',dtype=dtype,shape=shape);a.flush();del a
        savej(WORK/'allocated.json',{'complete':True,'groups':len(unique)})
    means=np.load(WORK/'mean.npy',mmap_mode='r+');m2=np.load(WORK/'m2.npy',mmap_mode='r+');counts=np.load(WORK/'n.npy',mmap_mode='r+')
    if (WORK/'postimage.npz').exists():state=apply_journal(WORK,means,m2,counts)
    elif (WORK/'progress.json').exists():state=json.loads((WORK/'progress.json').read_text())
    else:state={'next_shard':0,'global_n':0,'global_mean':np.zeros(2112).tolist(),'global_m2':np.zeros(2112).tolist()}
    start=int(state['next_shard']);gn=int(state['global_n']);gm=np.array(state['global_mean']);gv=np.array(state['global_m2'])
    bucket_order=np.argsort(r['mean_shard'],kind='stable');cuts=np.r_[0,np.cumsum(np.bincount(r['mean_shard'],minlength=256))]
    # Fixed metadata-only fixture: selected highest-support cell/source plus first 32 rows.
    anchor=int(np.argmax(expected));fixture_groups=unique[anchor]
    for j in range(start,min(args.stop_after,256)):
        t=time.time();entry=entries[j];p=Path(entry['mean']);st=p.stat()
        assert st.st_size==entry['mean_bytes'] and st.st_mtime_ns==entry['mean_mtime_ns']
        payload=p.read_bytes();digest=hashlib.sha256(payload).hexdigest();assert digest==entry['mean_sha256']
        f=io.BytesIO(payload);version=np.lib.format.read_magic(f)
        shape,fortran,dtype=np.lib.format._read_array_header(f,version)
        assert not fortran and dtype==np.dtype('<f4') and shape[1]==2112
        q=bucket_order[cuts[j]:cuts[j+1]];pos=r['mean_row'][q]
        assert np.all(pos>=0) and np.all(pos<shape[0])
        # Opaque full-file integrity read above; interpret only already admitted rows.
        z=np.frombuffer(payload,dtype=dtype,offset=f.tell()).reshape(shape)[pos].astype(np.float64)
        assert np.isfinite(z).all()
        theta=z@V.T+offset
        del payload
        take=np.unique(np.r_[np.arange(min(32,len(q))),np.flatnonzero(inverse[q]==anchor)])
        if j<2:
            savez(E/'run'/f'oracle_{j:03d}.npz',capture_id=ids[q[take]],z=z[take],theta=theta[take],
                  group=keys[q[take]],shard=np.full(len(take),j),positions=pos[take])
        g,n,mean,variance=batch_moments(theta,inverse[q])
        # Independent global accumulator sees rows and no cell/group labels.
        bm=theta.mean(axis=0);centered=theta-bm;bv=np.einsum('ij,ij->j',centered,centered)
        gn,gm,gv=merged(np.asarray(gn),gm,gv,np.asarray(len(theta)),bm,bv);gn=int(gn)
        nn,mm,vv=merged(counts[g],means[g],m2[g],n,mean,variance)
        assert np.isfinite(mm).all() and np.isfinite(vv).all() and np.all(vv>=0)
        compute_seconds=time.time()-t
        savez(WORK/'postimage.npz',groups=g,n=nn,mean=mm,m2=vv,next_shard=j+1,global_n=gn,global_mean=gm,global_m2=gv)
        journal_bytes=(WORK/'postimage.npz').stat().st_size
        state=apply_journal(WORK,means,m2,counts)
        rec={'shard':j,'eligible_rows':len(q),'source_rows':shape[0],'source_bytes':st.st_size,'source_sha256':digest,
             'seconds':time.time()-t,'compute_and_read_seconds':compute_seconds,'journal_bytes':journal_bytes,
             'cumulative_rows':gn,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        savej(E/'run'/f'shard_{j:03d}.json',rec);log('shard_completed',**rec)
        del z,theta,centered,mean,variance,mm,vv
    if state['next_shard']==256:
        assert gn==len(ids) and np.array_equal(counts,expected)
        # Full output verification once, not a repeated source read.
        outputs=[]
        for name in ['mean.npy','m2.npy','n.npy','groups.npz','progress.json','binding.json']:
            p=WORK/name;outputs.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
        savej(E/'run/complete.json',{'complete':True,'capture_count':gn,'group_count':len(unique),
              'outputs':outputs,'wall_seconds_this_invocation':time.time()-t0,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'source_script_sha256':sha(__file__),'binding':binding})
    log('invocation_complete',next_shard=state['next_shard'],seconds=time.time()-t0)

if __name__=='__main__':main()
