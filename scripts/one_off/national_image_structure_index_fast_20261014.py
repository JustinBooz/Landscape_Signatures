#!/usr/bin/env python3
"""Bit-identical index continuation using contiguous axis rows.

Only resumes committed index tiles; original scores and thresholds are unchanged.
"""
import sys,time
import numpy as np
import national_image_structure_20261014 as c

def run(out):
    assert c.read(out/'INGEST_COMPLETE.json')['complete']
    assert c.read(out/'INDEX_LAYOUT_BENCHMARK.json')['all_three_tail_masks_bit_identical_to_running_implementation']
    q=np.load(out/'thresholds.npy');qhash=c.file_sha(out/'thresholds.npy');started=time.monotonic();reused=0;new=0
    for rec in c.read(out/'TILES.json'):
        t=rec['tile'];rp=out/'bits'/f'{t:05d}.json'
        if rp.exists():
            prior=c.read(rp);assert prior['thresholds_sha256']==qhash
            for a in prior['artifacts']:assert c.file_sha(a['path'])==a['sha256']
            reused+=1;continue
        c.free_guard();ts=time.monotonic();x=np.ascontiguousarray(np.load(out/'tiles'/f'{t:05d}.npy').T,dtype=np.float32);n=x.shape[1];arts=[]
        for tail in range(3):
            p=out/'bits'/f'{t:05d}_t{tail}.npy';b=np.zeros((c.M,(n+63)//64),np.uint64)
            for a in range(0,c.D,32):
                end=min(c.D,a+32);v=x[a:end]
                b[2*a:2*end:2]=c.packed(v<=q[tail,0,a:end,None]);b[2*a+1:2*end:2]=c.packed(v>=q[tail,1,a:end,None])
            c.save_array(p,b);arts.append(c.artifact(p));del b
        c.write_json(rp,dict(complete=True,tile=t,rows=n,artifacts=arts,thresholds_sha256=qhash,producer=c.file_sha(__file__)))
        new+=1;c.log('FAST INDEX tile',t+1,'seconds',round(time.monotonic()-ts,2));del x
    c.write_json(out/'INDEX_COMPLETE.json',dict(complete=True,seconds_this_continuation=time.monotonic()-started,reused_verified_tiles=reused,new_tiles=new,thresholds=c.artifact(out/'thresholds.npy'),marginals=c.artifact(out/'stratum_marginals.npy'),population_quantiles='Exact full-population linear float16 quantiles; inclusive ties; unchanged across implementations',tails=c.TAILS,optimization=dict(producer=c.file_sha(__file__),equivalence_benchmark=c.artifact(out/'INDEX_LAYOUT_BENCHMARK.json')),interrupted_original_phase='Original index stopped at committed-tile boundary protocol; any uncommitted tile is rebuilt'))
    c.screen(out,c.lib(out))

if __name__=='__main__':
    sys.stdout=(c.OUT/'execution.log').open('a',buffering=1);sys.stderr=sys.stdout;run(c.OUT)
