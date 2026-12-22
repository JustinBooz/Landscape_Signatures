"""Bounded serialization of unchanged LocalHead factors; same shard format."""
import numpy as np

def install(GL, max_bytes=256<<20):
 def save(self,dirpath,shard_windows=1<<18):
  from pathlib import Path
  from explanatory_axes.multilevel.store import atomic_json,atomic_npz,sha
  d=Path(dirpath);d.mkdir(parents=True,exist_ok=True)
  off=self.off.cpu().numpy();ks=self.ksize.cpu().numpy();W=self.n_windows
  lookup={int(w):(R,i) for _,(wid,R) in self.buckets.items() for i,w in enumerate(wid.cpu().tolist())}
  shards=[];a=0
  while a<W:
   b=a;size=0
   while b<W and b-a<int(shard_windows):
    n=int(ks[b])**2*8
    if b>a and size+n>max_bytes:break
    size+=n;b+=1
   # One window at a time: no giant vectorized index tensor or host factor copy.
   flat=np.empty(size//8,dtype=np.float64);at=0
   for w in range(a,b):
    R,i=lookup[w];x=R[i].detach().cpu().numpy().reshape(-1);flat[at:at+len(x)]=x;at+=len(x)
   lo,hi=int(off[a]),int(off[b]);p=d/f'shard_{len(shards):05d}.npz'
   atomic_npz(p,keys=self.keys[a:b].cpu().numpy(),ksize=ks[a:b],n_coords=self.n_coords[a:b].cpu().numpy(),pool=self.pool[a:b].cpu().numpy(),Z=self.Z[lo:hi].cpu().numpy(),lm=self.lm[lo:hi].cpu().numpy(),R=flat,center_raw=self.center_raw[lo:hi].cpu().numpy() if self.centred else np.zeros(0))
   shards.append(dict(file=p.name,windows=[a,b],features=[lo,hi],sha256=sha(p),bytes=p.stat().st_size));a=b
  man=dict(self.summary(),jitter=self.jitter,centring_weight=self.centring_weight,shards=shards,shard_windows=int(shard_windows),layout='local_head_v1')
  atomic_json(d/'manifest.json',man);return man
 GL.LocalHead.save=save
