#!/usr/bin/env python3
"""Full-population, full-coordinate review options from the frozen release.

This is an exploratory coverage instrument. It does NOT certify a final mixed
image design or impose semantic categories. Every supported canonical capture is
scanned. Twelve geometric prototypes are a review aid, not landscape types.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline'))
from explanatory_axes.multilevel.store import same_identity
CONFIG=ROOT/'config/human_study_options_20261009.json'
CACHE=Path('/media/jubooz/DISK_4/human_study_options_20261009/model_cache')

def cached_array(source,entry):
    """Byte-identical SSD staging, source checked before/after copy; resumable."""
    CACHE.mkdir(parents=True,exist_ok=True);dest=CACHE/source.name;rp=dest.with_suffix('.json')
    stat=source.stat();assert stat.st_size==entry['bytes'] and stat.st_mtime_ns==entry['mtime_ns']
    if rp.exists():
        record=json.loads(rp.read_text());assert record['source']==entry
        ds=dest.stat();assert ds.st_size==entry['bytes'] and ds.st_mtime_ns==record['cache_mtime_ns']
        return dest
    start=time.time();h=hashlib.sha256();tmp=dest.with_suffix('.tmp')
    with source.open('rb') as a,tmp.open('wb') as b:
        for chunk in iter(lambda:a.read(8<<20),b''):h.update(chunk);b.write(chunk)
    assert source.stat().st_mtime_ns==stat.st_mtime_ns and source.stat().st_size==stat.st_size
    # Source sampling now hits the just-read pages rather than random disk seeks.
    assert same_identity(entry) and sha(tmp)==h.hexdigest()
    tmp.replace(dest);dump(rp,dict(source=entry,sha256=h.hexdigest(),cache_mtime_ns=dest.stat().st_mtime_ns))
    print(json.dumps(dict(stage='lossless_ssd_cache',shard=source.name,bytes=stat.st_size,seconds=time.time()-start)),flush=True)
    return dest

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)

def load():
    c=json.loads(CONFIG.read_text());r=Path(c['model_root']);out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
    freeze=json.loads((r/'release/freeze.json').read_text());s=json.loads((r/'release/scores.json').read_text())
    assert freeze['primary']==s['model'] and s['axes']==2112
    binding=dict(config_sha256=sha(CONFIG),freeze_sha256=sha(r/'release/freeze.json'),scores_sha256=sha(r/'release/scores.json'),code_sha256=sha(__file__))
    p=out/'model_inputs.json'
    if p.exists():assert json.loads(p.read_text())==binding,'Changed inputs; use a new generation'
    else:dump(p,binding)
    return c,r,out,s

def arrays(s):
    for p in s['capture_shards']:
        with np.load(p) as a:
            ids=a['capture_id'].copy();mp=Path(str(a['mean_path']))
        # The release manifest's reduction receipt binds both large arrays.
        receipt=json.loads(Path(p).with_suffix('.json').read_text())
        entry=next(x for x in receipt['arrays'] if Path(x['path']).resolve()==mp.resolve())
        mp=cached_array(mp,entry)
        x=np.load(mp,mmap_mode='r')
        assert x.shape==(len(ids),s['axes'])
        yield ids,x

def seed_vectors(s,k,seed):
    rng=np.random.default_rng(seed);targets=np.sort(rng.choice(s['captures'],k,replace=False));offset=0;v=[];i=[]
    for ids,x in arrays(s):
        take=targets[(targets>=offset)&(targets<offset+len(ids))]-offset
        if len(take):v.extend(np.array(x[take]));i.extend(ids[take].tolist())
        offset+=len(ids)
    assert offset==s['captures'] and len(v)==k
    return np.array(v,dtype=np.float64),i

def distances(x,centres):
    return np.sqrt(np.maximum(0,np.einsum('ij,ij->i',x,x)[:,None]+np.einsum('ij,ij->i',centres,centres)[None,:]-2*x@centres.T))

def iterate(s,centres):
    """One monotone MM / Weiszfeld step for sum of nearest Euclidean distances."""
    k,d=centres.shape;tot=np.zeros((k,d));w=np.zeros(k);n=np.zeros(k,np.int64);loss=0.;seen=0
    for shard,(ids,values) in enumerate(arrays(s)):
        for a in range(0,len(ids),4096):
            x=np.asarray(values[a:a+4096],np.float64)
            if not np.isfinite(x).all():raise ValueError('Nonfinite model values; do not impute')
            dist=distances(x,centres);group=dist.argmin(1);near=dist[np.arange(len(x)),group]
            loss+=near.sum();seen+=len(x)
            for j in range(k):
                use=group==j
                if use.any():
                    # Positive numerical smoothing avoids singular updates at a seed.
                    ww=1/np.maximum(near[use],1e-8)
                    tot[j]+=ww@x[use];w[j]+=ww.sum();n[j]+=use.sum()
        if shard%32==0:print(json.dumps(dict(stage='coverage_pass',shard=shard,rows=seen)),flush=True)
    answer=centres.copy();answer[w>0]=tot[w>0]/w[w>0,None]
    assert seen==s['captures']
    return answer,dict(mean_nearest_distance=float(loss/seen),counts=n.tolist(),captures=seen)

def fit():
    c,r,out,s=load();directory=out/'coverage';directory.mkdir(exist_ok=True)
    start=time.time();state=directory/'state.json'
    if state.exists():
        rec=json.loads(state.read_text());centres=np.load(directory/rec['centres']);begin=rec['next_iteration'];history=rec['history']
    else:
        centres,ids=seed_vectors(s,c['coverage_groups'],c['seed']);begin=0;history=[]
        dump(directory/'initialization.json',dict(capture_ids=ids,meaning='Uniform initialization only; every capture remains eligible and is scored in every pass'))
    for it in range(begin,c['coverage_iterations']):
        centres,metrics=iterate(s,centres);metrics['iteration']=it;history.append(metrics)
        np.save(directory/f'centres_{it+1:02d}.npy',centres)
        dump(state,dict(next_iteration=it+1,centres=f'centres_{it+1:02d}.npy',history=history))
        print(json.dumps(dict(stage='iteration_complete',**metrics)),flush=True)
    dump(directory/'FIT.json',dict(iterations=c['coverage_iterations'],history=history,seconds=time.time()-start,status='bounded exploratory coverage search; no convergence or global-optimality claim',all_coordinates=s['axes'],all_supported_captures=s['captures'],final_design=False))

def tests():
    # Independent scalar distance and majorization checks; no production inputs.
    x=np.array([[0.,0.],[1.,2.],[3.,2.],[9.,8.],[10.,10.]])
    centres=np.array([[0.3,0.4],[8.,9.]])
    dd=distances(x,centres)
    assert np.allclose(dd,cdist(x,centres))
    assert np.allclose(dd,[[sum((a-b)**2 for a,b in zip(row,c))**.5 for c in centres] for row in x])
    old=dd.min(1).sum();g=dd.argmin(1)
    for j in range(2):
        xx=x[g==j];ww=1/np.maximum(dd[g==j,j],1e-8);centres[j]=ww@xx/ww.sum()
    assert cdist(x,centres).min(1).sum()<=old+1e-12
    print('PASS: independent distances and objective update')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['test','fit']);a=ap.parse_args()
    tests() if a.action=='test' else fit()
