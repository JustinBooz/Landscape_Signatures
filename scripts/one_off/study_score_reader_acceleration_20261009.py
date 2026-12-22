#!/usr/bin/env python3
"""Read-only metadata cache for the unchanged full-score coverage algorithm.

Every large array still passes the original native-cache validation. The small
capture-ID/descriptor inputs are loaded once, not repeatedly from a busy HDD.
"""
import concurrent.futures as cf,json,sys,time
from pathlib import Path
import numpy as np
import build_study_model_options_20261009 as B


def install():
    c,r,out,s=B.load();began=time.time()
    def read(p):
        p=Path(p);payload=p.read_bytes();rp=p.with_suffix('.json');descriptor=rp.read_bytes()
        import io,hashlib
        with np.load(io.BytesIO(payload)) as z:ids=z['capture_id'].copy();mp=Path(str(z['mean_path']))
        assert np.all(ids[1:]>ids[:-1]);ids.setflags(write=False)
        receipt=json.loads(descriptor);entry=next(x for x in receipt['arrays'] if Path(x['path']).resolve()==mp.resolve())
        return str(p),(ids,mp,entry),dict(path=str(p),ids_sha256=hashlib.sha256(payload).hexdigest(),receipt_sha256=hashlib.sha256(descriptor).hexdigest())
    cache={};inputs=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for key,value,rec in pool.map(read,s['capture_shards']):cache[key]=value;inputs.append(rec)
    assert sum(len(v[0]) for v in cache.values())==s['captures']
    def arrays(manifest):
        for key in manifest['capture_shards']:
            ids,mp,entry=cache[key];dest=B.cached_array(mp,entry);x=np.load(dest,mmap_mode='r');assert x.shape==(len(ids),manifest['axes']);yield ids,x
    # Same IDs, source descriptors, validation and memory-mapped arrays. Neither
    # distance, weighting, initialization, iteration nor candidate count changes.
    B.arrays=arrays
    binding=dict(code_sha256=B.sha(__file__),base_code_sha256=B.sha(B.__file__),sources=inputs,meaning='Read-only metadata preload; unchanged native score arrays and algorithm')
    record=out/'reader_acceleration_inputs.json'
    if record.exists():assert json.loads(record.read_text())==binding
    else:B.dump(record,binding)
    print(json.dumps(dict(stage='capture_metadata_preload',shards=len(cache),seconds=time.time()-began)),flush=True)

if __name__=='__main__':
    install();B.fit()
