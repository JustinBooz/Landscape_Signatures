#!/usr/bin/env python3
"""Exact whole-image membership lookup, including pairs not nominated for review.

Packed masks replace a multi-billion-entry expanded membership table. Lookup
reads two small mask rows per tile, never original images or visual score arrays.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from national_image_structure_20261014 import OUT,read

def features_for(candidate,out=OUT):
    rows=read(Path(out)/'NOMINATIONS.json')['pairs']
    found=[r for r in rows if r['id']==candidate]
    if len(found)!=1:raise KeyError(candidate)
    return found[0]['features']

def member_rows(features,*,out=OUT,tail=1,role='joint',_tiles=None,_bitmaps=None):
    out=Path(out);a,b=map(int,features)
    if not (0<=a<4224 and 0<=b<4224 and a//2!=b//2 and tail in (0,1,2)):raise ValueError('Two different valid signed axes and tail index0/1/2 required')
    if role not in ('joint','a_only','b_only'):raise ValueError('Unknown membership role')
    result=[]
    for rec in (_tiles if _tiles is not None else read(out/'TILES.json')):
        bits=_bitmaps[rec['tile']] if _bitmaps is not None else np.load(out/'bits'/f'{rec["tile"]:05d}_t{tail}.npy',mmap_mode='r')
        mask=(bits[a]&bits[b]) if role=='joint' else (bits[a]&~bits[b]) if role=='a_only' else (~bits[a]&bits[b])
        take=np.flatnonzero(np.unpackbits(np.ascontiguousarray(mask).view(np.uint8),bitorder='little')[:rec['rows']])
        if len(take):result.append((take+rec['start_row']).astype(np.int32))
    return np.concatenate(result) if result else np.empty(0,np.int32)

class MembershipIndex:
    """Batch study access: metadata loads once; masks remain memory-mapped.

    Use as a context manager. iter_candidate_rows streams one result at a time,
    avoiding a dense images-by-patterns table or repeated metadata decoding.
    """
    def __init__(self,out=OUT,columns=None):
        self.out=Path(out);self.tiles=read(self.out/'TILES.json');self.metadata=pd.read_parquet(self.out/'metadata.parquet',columns=columns)
        self.candidates={r['id']:r['features'] for r in read(self.out/'NOMINATIONS.json')['pairs']};self._maps={}
        assert len(self.metadata)==sum(t['rows'] for t in self.tiles)
    def rows(self,*,candidate=None,features=None,tail=1,role='joint'):
        if (candidate is None)==(features is None):raise ValueError('Supply exactly one candidate or feature pair')
        if tail not in (0,1,2):raise ValueError('Tail index must be0/1/2')
        if features is None:features=self.candidates[candidate]
        if tail not in self._maps:self._maps[tail]={r['tile']:np.load(self.out/'bits'/f'{r["tile"]:05d}_t{tail}.npy',mmap_mode='r') for r in self.tiles}
        return member_rows(features,out=self.out,tail=tail,role=role,_tiles=self.tiles,_bitmaps=self._maps[tail])
    def images(self,**kwargs):return self.metadata.iloc[self.rows(**kwargs)].copy()
    def iter_candidate_rows(self,candidates=None,*,tail=1,role='joint'):
        for cid in (self.candidates if candidates is None else candidates):yield cid,self.rows(candidate=cid,tail=tail,role=role)
    def close(self):
        for maps in self._maps.values():
            for value in maps.values():value._mmap.close()
        self._maps.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def load_memberships(candidate=None,*,features=None,out=OUT,tail=1,role='joint',columns=None):
    if (candidate is None)==(features is None):raise ValueError('Supply exactly one candidate ID or feature pair')
    if features is None:features=features_for(candidate,out)
    rows=member_rows(features,out=out,tail=tail,role=role)
    metadata=pd.read_parquet(Path(out)/'metadata.parquet',columns=columns)
    return metadata.iloc[rows].copy()

def pair_measurement(features,*,out=OUT):
    out=Path(out);a,b=map(int,features)
    if not (0<=a<4224 and 0<=b<4224 and a//2!=b//2):raise ValueError('Different axes required')
    count=np.load(out/'pair_counts.npy',mmap_mode='r');expected=np.load(out/'pair_expected.npy',mmap_mode='r');q=np.load(out/'thresholds.npy')
    c=int(count[a,b]);e=float(expected[a,b])
    return dict(features=[a,b],conditions=[dict(axis=i//2,axis_number=i//2+1,pole='high' if i%2 else 'low',threshold=float(q[1,i%2,i//2])) for i in (a,b)],joint_views=c,marginal_A=int(count[a,a]),marginal_B=int(count[b,b]),stratified_independence_expected=e,lift=c/e if e else None,unit='individual supported canonical photograph')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate');p.add_argument('--features',nargs=2,type=int);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--role',choices=['joint','a_only','b_only'],default='joint');p.add_argument('--export',type=Path);a=p.parse_args()
    f=features_for(a.candidate,a.out) if a.candidate else a.features
    if f is None:p.error('Provide --candidate or --features')
    print(json.dumps(pair_measurement(f,out=a.out),indent=2))
    if a.export:
        result=load_memberships(features=f,out=a.out,role=a.role);result.to_parquet(a.export,index=False);print('Exported',len(result),'image memberships to',a.export)
