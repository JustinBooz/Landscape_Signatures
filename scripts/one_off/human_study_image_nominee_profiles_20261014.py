#!/usr/bin/env python3
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import json,time
import numpy as np
from human_study_image_inventory_nominees_20261014 import OUT,DATA,NAT,save,sha,ROOT
import human_study_reselection_context_20261013 as context

def main():
 receipt=json.loads((OUT/'NOMINATION_COMPLETE.json').read_text());assert receipt['complete']
 ids=np.array(json.loads((OUT/'NOMINEE_CAPTURE_IDS.json').read_text()),np.int64)
 path=DATA/'profiles.npy';progress=DATA/'PROFILE_PROGRESS.json';binding=sha(OUT/'NOMINEE_CAPTURE_IDS.json');start=0
 if progress.exists():
  d=json.loads(progress.read_text());assert d['binding']==binding;start=d['next_shard'];x=np.lib.format.open_memmap(path,mode='r+')
 else:x=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(ids),2112));x[:]=np.nan
 began=time.monotonic()
 for shard in range(start,256):
  wanted=np.flatnonzero(ids%256==shard)
  if len(wanted):
   p=context.SHARDS/f'captures_{shard:03d}.npz';r=json.loads(p.with_suffix('.json').read_text())
   with np.load(p) as z:cid=z['capture_id']
   mp=p.with_suffix('.mean.npy');before=mp.stat();v=np.load(mp);pos=np.searchsorted(cid,ids[wanted]);assert np.array_equal(cid[pos],ids[wanted]);assert np.isfinite(v[pos]).all()
   e=next(a for a in r['arrays'] if a['path'].split('/')[-1]==mp.name);context.sampled_identity(mp,e);assert before.st_mtime_ns==mp.stat().st_mtime_ns;x[wanted]=v[pos];del v
  x.flush();save(progress,dict(binding=binding,next_shard=shard+1,total=256,seconds=time.monotonic()-began));print('profiles',shard+1,flush=True)
 assert np.isfinite(x).all();national=np.load(NAT/'capture_id.npy');lookup=np.full(int(national.max())+1,-1,np.int32);lookup[national]=np.arange(len(national),dtype=np.int32);ni=lookup[ids];assert (ni>=0).all() and np.array_equal(national[ni],ids)
 arrays={'capture_id':ids,'environment_raw10':np.load(NAT/'env10.npy',mmap_mode='r')[ni],'geographic8':np.load(NAT/'geo8.npy',mmap_mode='r')[ni],'xy':np.c_[np.load(NAT/'e.npy',mmap_mode='r')[ni],np.load(NAT/'n.npy',mmap_mode='r')[ni]]}
 for name in ['source','year','n_views','usable']:arrays[name]=np.load(NAT/(name+'.npy'),mmap_mode='r')[ni]
 with np.load(context.AXES) as z:arrays['configuration64']=context.configuration(x,z['scene_V'],z['scene_mean'])
 for name,a in arrays.items():np.save(DATA/(name+'.npy'),a)
 arrays['profiles']=x
 save(OUT/'SCREEN_COMPLETE.json',dict(complete=True,nominees=len(ids),upstream_nomination_receipt_sha256=sha(OUT/'NOMINATION_COMPLETE.json'),arrays={name:dict(path=str(DATA/(name+'.npy')),sha256=sha(DATA/(name+'.npy')),shape=list(a.shape)) for name,a in arrays.items()},meaning='Frozen capture-mean profiles for full-image-discovery nominees; pattern roles remain exact per-image memberships, not inferred from these means.'))
if __name__=='__main__':main()
