#!/usr/bin/env python3
"""Losslessly reconstruct slow-disk capture means from the same SSD view scores.

The release's exact mean-reduction rule is reused: float16 stored view scores,
float64 sum, divide by view count, float32 output. Each result must match the
original release's sampled file SHA before it may populate the SSD cache.
"""
import concurrent.futures as cf,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
from build_study_model_options_20261009 import CACHE,dump,sha
from explanatory_axes.multilevel.store import _sampled_sha256
RELEASE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')

def reduce_mean(ids,values):
    order=np.argsort(ids,kind='stable');ids=ids[order];values=values[order]
    starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1];n=np.diff(np.r_[starts,len(ids)])
    # Axis-blocking bounds peak RAM and makes the reduction cache-friendly.
    result=np.empty((len(starts),values.shape[1]),np.float32)
    for a in range(0,values.shape[1],128):
        z=np.array(values[:,a:a+128],dtype=np.float64,order='C')
        result[:,a:a+128]=(np.add.reduceat(z,starts,axis=0)/n[:,None]).astype(np.float32)
    # The original accumulator starts at positive zero. A one-view reduceat
    # otherwise preserves stored negative zero, despite equal numeric values.
    result[result==0]=0.
    return ids[starts],n,result

def tests():
    rng=np.random.default_rng(1945);ids=rng.integers(0,40,200);x=rng.normal(size=(200,300)).astype(np.float16)
    u,n,z=reduce_mean(ids,x);expected=np.stack([x[ids==i].astype(np.float64).mean(0).astype(np.float32) for i in u])
    assert np.array_equal(z.view(np.uint32),expected.view(np.uint32));assert np.array_equal(n,[sum(ids==i) for i in u])
    _,_,zeros=reduce_mean(np.array([0,1]),np.array([[-0.,0.],[-0.,-0.]],np.float16));assert not zeros.view(np.uint32).any()
    print('PASS: exact float16-to-float64 reduction, identities and view counts',flush=True)

def main():
    tests();s=json.loads((RELEASE/'release/scores.json').read_text());CACHE.mkdir(parents=True,exist_ok=True);spool=CACHE/'view_spool';spool.mkdir(exist_ok=True)
    targets={};entries={}
    for p in s['capture_shards']:
        p=Path(p);b=int(p.stem.split('_')[-1])
        with np.load(p) as z:mp=Path(str(z['mean_path']))
        if (CACHE/mp.name).with_suffix('.json').exists():continue
        entry=next(x for x in json.loads(p.with_suffix('.json').read_text())['arrays'] if Path(x['path']).resolve()==mp.resolve())
        targets[b]=p;entries[b]=(mp,entry)
    dtype=np.dtype([('capture','<i8'),('scores','<f2',(s['axes'],))]);binding=dict(scores_sha256=sha(RELEASE/'release/scores.json'),target_buckets=sorted(targets),dtype=str(dtype),code_sha256=sha(__file__))
    mark=spool/'COMPLETE.json';started=time.time()
    if mark.exists():
        old=json.loads(mark.read_text());assert old['scores_sha256']==binding['scores_sha256'] and old['dtype']==binding['dtype']
        assert sha(spool/'producer_at_run.py')==old['code_sha256']
        assert set(targets)<=set(old['target_buckets'])
    else:
        (spool/'producer_at_run.py').write_bytes(Path(__file__).read_bytes())
        handles={b:open(spool/f'{b:03d}.bin','wb',buffering=1<<20) for b in targets}
        keep=np.zeros(256,bool);keep[list(targets)]=True
        def read(entry):
            p=Path(entry['path']);assert p.stat().st_size==entry['bytes'] and p.stat().st_mtime_ns==entry['mtime_ns']
            with np.load(p) as z:return z['capture_id'],z['scores']
        files=s['view_scores']['files']
        try:
            with cf.ThreadPoolExecutor(max_workers=4) as pool:
                for first in range(0,len(files),64):
                    for ids,values in pool.map(read,files[first:first+64]):
                        assert values.dtype==np.float16 and np.isfinite(values).all()
                        bucket=ids%256;use=keep[bucket];ids=ids[use];values=values[use];bucket=bucket[use]
                        order=np.argsort(bucket,kind='stable');ids=ids[order];values=values[order];bucket=bucket[order]
                        starts=np.r_[0,np.flatnonzero(bucket[1:]!=bucket[:-1])+1,len(bucket)]
                        for a,b in zip(starts[:-1],starts[1:]):
                            if b==a:continue
                            record=np.empty(b-a,dtype=dtype);record['capture']=ids[a:b];record['scores']=values[a:b];handles[int(bucket[a])].write(record.tobytes())
                    if first%1024==0:print(json.dumps(dict(stage='view_spool',shards=min(first+64,len(files)),total=len(files),seconds=time.time()-started)),flush=True)
        finally:
            for h in handles.values():h.close()
        dump(mark,binding)
    # Work backwards while the ordinary copy advances forwards. Never race an
    # in-flight ordinary copy, indicated by its distinct temporary file.
    for b,p in sorted(targets.items(),reverse=True):
        mp,entry=entries[b];dest=CACHE/mp.name;rp=dest.with_suffix('.json')
        if rp.exists() or dest.with_suffix('.tmp').exists():continue
        raw=np.fromfile(spool/f'{b:03d}.bin',dtype=dtype);ids,n,z=reduce_mean(raw['capture'],raw['scores']);del raw
        with np.load(p) as original:assert np.array_equal(ids,original['capture_id']) and np.array_equal(n,original['n_views'])
        tmp=dest.with_suffix('.reduced.tmp')
        with tmp.open('wb') as f:np.save(f,z)
        assert tmp.stat().st_size==entry['bytes']
        assert _sampled_sha256(tmp,tmp.stat().st_size)==entry['sampled_sha256'],f'Capture {b}: recomputed values fail original release digest'
        digest=sha(tmp)
        # The ordinary staging job may have copied this shard while we reduced.
        # It installs the same verified bytes, so accepting either is safe.
        if rp.exists():tmp.unlink();continue
        tmp.replace(dest);dump(rp,dict(source=entry,sha256=digest,cache_mtime_ns=dest.stat().st_mtime_ns,reconstructed_from=sha(mark),reduction_code_sha256=sha(__file__),verified_against_original_sampled_sha256=True))
        print(json.dumps(dict(stage='verified_capture_reduction',bucket=b,captures=len(ids),seconds=time.time()-started)),flush=True)
    dump(CACHE/'RECONSTRUCTED.json',dict(complete=True,targets=len(targets),seconds=time.time()-started,source='same frozen visual-only view-score arrays',same_native_coordinates=True))

if __name__=='__main__':main()
