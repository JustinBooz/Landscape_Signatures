import sys,time
import numpy as np
import pandas as pd
import national_image_structure_20261014 as c
o=c.OUT;start=time.monotonic();a=1232;feature=2*a;q=np.load(o/'thresholds.npy')[1,0,a]
strata=pd.read_parquet(o/'metadata.parquet',columns=['stratum']).stratum.to_numpy();h=np.zeros((20,65536),np.uint64);mismatch=[]
sys.stdout=(o/'discrepancy.log').open('a',buffering=1);sys.stderr=sys.stdout
for t in c.read(o/'TILES.json'):
    x=np.load(o/'tiles'/f'{t["tile"]:05d}.npy',mmap_mode='r');v=np.array(x[:,a],dtype=np.float64);raw=v.astype(np.float16).view(np.uint16);keys=np.where(raw&32768,~raw,raw^32768).astype(np.uint16)
    b=np.load(o/'bits'/f'{t["tile"]:05d}_t1.npy',mmap_mode='r');bits=np.unpackbits(np.ascontiguousarray(b[feature]).view(np.uint8),bitorder='little')[:len(v)].astype(bool);direct=v<=q
    ix=np.flatnonzero(bits!=direct)
    if len(ix):mismatch.append(dict(tile=t['tile'],rows=ix.tolist(),values=v[ix].tolist(),direct=direct[ix].tolist(),packed=bits[ix].tolist()))
    s=strata[t['start_row']:t['start_row']+t['rows']]
    for k in range(20):h[k]+=np.bincount(keys[s==k],minlength=65536).astype(np.uint64)
    if t['tile']%20==0:c.log('DISCREPANCY tile',t['tile'],'mismatched',len(mismatch))
old=np.load(o/'histograms.npy',mmap_mode='r')[:,a].astype(np.int64);delta=h.astype(np.int64)-old;where=np.argwhere(delta!=0)
c.write_json(o/'DISCREPANCY_AUDIT.json',dict(complete=True,axis=a,threshold=float(q),mask_mismatches=mismatch,histogram_mismatches=[dict(stratum=int(s),key=int(k),value=float(c.VALUES[k]),direct=int(h[s,k]),stored=int(old[s,k])) for s,k in where],seconds=time.monotonic()-start))
c.log('DISCREPANCY COMPLETE',len(mismatch),'mask tiles',len(where),'histogram cells')
