#!/usr/bin/env python3
"""Checkpointed frame sorting variables from complete continuous 8x8 evidence."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
BASE=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
OUT=BASE/'frame_summary'
SPEC=ROOT/'v2/full_corpus_region_summary_20260924.md'
NAMES=['landscape','capture','mixed','tunnel','uncertain']
PREFIXES={
    'apple':'fov_capped__corrected-apple',
    'commons':'native__corrected-commonscore',
    'flickr':'native__corrected-flickrcore',
    'google':'fov90__corrected-google',
    'mapillary_expansion':'native_corrected__expansion-mapillary_expansion',
    'mapillary_pano':'fov90__corrected-mapillary_pano',
    'mapillary_pano_ch':'fov90__corrected-mapillary_pano_ch',
    'mapillary_sequence':'native__corrected-mapillary_sequence',
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


def source(stem):
    matches=[s for s,p in PREFIXES.items() if stem.startswith(p+'-')]
    assert len(matches)==1,stem
    return matches[0]


def frame_stats(share,valid):
    assert share.ndim==3 and share.shape[1:]==(64,5) and valid.shape==share.shape[:2]
    assert np.isfinite(share[valid]).all()
    x=share.astype(np.float32)
    x[~valid]=np.nan
    count=valid.sum(axis=1).astype(np.uint8)
    mean=np.full((len(x),5),np.nan,np.float32)
    maximum=np.full_like(mean,np.nan)
    q90=np.full_like(mean,np.nan)
    good=count>0
    if good.any():
        mean[good]=np.nansum(x[good],axis=1)/count[good,None]
        maximum[good]=np.nanmax(x[good],axis=1)
        sorted_x=np.sort(np.where(valid[:,:,None],share.astype(np.float32),np.inf),axis=1)
        pos=.9*(count[good].astype(np.float32)-1)
        lo=np.floor(pos).astype(np.int64);hi=np.ceil(pos).astype(np.int64)
        ii=np.arange(good.sum())[:,None]
        jj=np.arange(5)[None,:]
        lo_val=sorted_x[good][ii,lo[:,None],jj]
        hi_val=sorted_x[good][ii,hi[:,None],jj]
        q90[good]=lo_val+(hi_val-lo_val)*(pos-lo)[:,None]
    return count,mean,maximum,q90


def battery():
    x=np.full((2,64,5),np.nan,np.float16);v=np.zeros((2,64),bool)
    x[0,0]=[.5,.25,0,.25,0];x[0,1]=[.25,.25,.25,.25,0];v[0,:2]=True
    c,m,ma,q=frame_stats(x,v)
    assert c.tolist()==[2,0] and np.isnan(m[1]).all()
    assert np.allclose(m[0],[.375,.25,.125,.25,0])
    assert np.allclose(ma[0],[.5,.25,.25,.25,0])
    assert np.isfinite(q[0]).all()
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT/'battery.json',dict(complete=True,checks=4,
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('battery PASS 4')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs'][str(SPEC)]==sha(SPEC)
    assert cert['inputs'][str(Path(__file__))]==sha(Path(__file__))
    parent=json.loads((BASE/'complete.json').read_text())
    assert parent['complete'] and parent['shards']==2028 and parent['frames']==16576564
    inventory=json.loads((INDEX/'inventory.json').read_text())
    decoded=np.load(INDEX/'patch_decode_valid.npy',mmap_mode='r')
    assert len(inventory)==2028 and int(decoded.sum())==16496270
    (OUT/'parts').mkdir(exist_ok=True)
    totals=[]
    for number,item in enumerate(inventory,1):
        stem=item['stem'];inp=BASE/'parts'/f'{stem}.npz'
        target=OUT/'parts'/f'{stem}.parquet';receipt=OUT/'parts'/f'{stem}.done.json'
        key=[sha(SPEC),sha(Path(__file__)),inp.stat().st_size,inp.stat().st_mtime_ns]
        if receipt.exists():
            r=json.loads(receipt.read_text())
            assert r['key']==key and target.exists() and sha(target)==r['output_sha256']
            totals.append(r);continue
        with np.load(inp,allow_pickle=False) as z:
            gi,share,valid=z['global_index'],z['shares'],z['valid']
        assert len(gi)==item['frames'] and len(share)==len(valid)==len(gi)
        assert not np.any(valid.any(axis=1)&~decoded[gi])
        count,mean,maximum,q90=frame_stats(share,valid)
        data=dict(global_index=gi,source=source(stem),valid_regions=count)
        for j,name in enumerate(NAMES):
            data['mean_'+name]=mean[:,j].astype(np.float16)
            data['max_'+name]=maximum[:,j].astype(np.float16)
            data['q90_'+name]=q90[:,j].astype(np.float16)
        tmp=target.with_suffix('.tmp.parquet')
        pd.DataFrame(data).to_parquet(tmp,index=False,compression='zstd')
        os.replace(tmp,target)
        r=dict(key=key,stem=stem,source=source(stem),frames=len(gi),
               valid_frames=int((count>0).sum()),valid_regions=int(count.sum()),
               output_sha256=sha(target))
        atomic_json(receipt,r);totals.append(r)
        if number%25==0 or number==len(inventory):
            atomic_json(OUT/'progress.json',dict(shards=number,total=2028,
                        frames=sum(t['frames'] for t in totals)))
            print(f'{number}/2028 frame summaries',flush=True)
    assert len(totals)==2028
    assert sum(t['frames'] for t in totals)==16576564
    # One known decoded input can have no positive region response; keep it
    # explicit rather than claiming that every decoded image had scored cells.
    valid_frames=sum(t['valid_frames'] for t in totals)
    assert valid_frames<=16496270 and valid_frames>=16496269
    by_source=pd.DataFrame(totals).groupby('source').agg(
        shards=('stem','size'),frames=('frames','sum'),
        valid_frames=('valid_frames','sum'),valid_regions=('valid_regions','sum')).reset_index()
    by_source.to_csv(OUT/'sources.csv',index=False)
    report=dict(complete=True,shards=2028,frames=16576564,
                valid_frames=valid_frames,valid_regions=sum(t['valid_regions'] for t in totals),
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),BASE/'complete.json',INDEX/'inventory.json']},
                products={'sources.csv':sha(OUT/'sources.csv')},
                scope='Per-frame continuous region-role summaries; no exterior probabilities or mask.')
    atomic_json(OUT/'complete.json',report)


if __name__=='__main__':
    import sys
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    battery() if sys.argv[1]=='battery' else run()
