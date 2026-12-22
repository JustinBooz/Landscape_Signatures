"""Exact observed-photo viewport queries; grid cells are display aggregation only."""
from __future__ import annotations
import hashlib,json,math,os,threading,time
from pathlib import Path
import numpy as np

SCOPE = 'Recorded photograph locations, not locations of every visible object or a continuous predicted landscape. Cell size is display aggregation; positional accuracy is not established by coordinate precision.'

def bounds(value):
    a=np.asarray(value,dtype=float)
    if a.shape!=(4,) or not np.isfinite(a).all() or a[0]>=a[2] or a[1]>=a[3]:raise ValueError('A finite increasing EPSG:2056 bounding box is required')
    if np.max(np.abs(a))>1e8:raise ValueError('Bounding box outside supported coordinates')
    return a

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def save(p,value):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

class SpatialIndex:
    def __init__(self,meta,cache,binding):
        self.meta=meta;self.e=meta.capture_e.to_numpy();self.n=meta.capture_n.to_numpy();self.lock=threading.Lock()
        if not np.isfinite(self.e).all() or not np.isfinite(self.n).all():raise ValueError('Nonfinite observation geography')
        cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);receipt=cache/'SPATIAL.json'
        paths={k:cache/(k+'.npy') for k in ('order','keys','offsets')}
        if receipt.exists():
            r=json.loads(receipt.read_text())
            if r['binding']!=binding or r['rows']!=len(meta):raise ValueError('Spatial index belongs to different metadata')
            for k,p in paths.items():
                if digest(p)!=r['sha256'][k]:raise ValueError('Spatial index changed')
        else:
            started=time.monotonic();x=np.floor(self.e/1000).astype(np.int64);y=np.floor(self.n/1000).astype(np.int64)
            if np.any(x<0) or np.any(y<0) or np.any(x>=100000) or np.any(y>=100000):raise ValueError('Unsupported LV95 index bounds')
            key=x*100000+y;order=np.argsort(key,kind='stable').astype(np.int32);keys,first=np.unique(key[order],return_index=True)
            offsets=np.r_[first,len(order)].astype(np.int64)
            for k,a in dict(order=order,keys=keys,offsets=offsets).items():
                tmp=paths[k].with_suffix('.tmp')
                with tmp.open('wb') as f:np.save(f,a);f.flush();os.fsync(f.fileno())
                tmp.replace(paths[k])
            r=dict(binding=binding,rows=len(meta),lookup_cell_m=1000,meaning='Lookup buckets only; exact float64 coordinates determine inclusion',sha256={k:digest(p) for k,p in paths.items()},seconds=time.monotonic()-started)
            save(receipt,r)
        self.order=np.load(paths['order'],mmap_mode='r');self.keys=np.load(paths['keys'],mmap_mode='r');self.offsets=np.load(paths['offsets'],mmap_mode='r')
        self.x=self.keys//100000;self.y=self.keys%100000
        if self.order.shape!=(len(meta),) or len(self.offsets)!=len(self.keys)+1 or self.offsets[-1]!=len(meta):raise ValueError('Spatial index shape mismatch')
        self.binding=r
    def rows(self,bbox):
        b=bounds(bbox);lo=np.floor(b[:2]/1000);hi=np.ceil(b[2:]/1000)
        cells=np.flatnonzero((self.x>=lo[0])&(self.x<hi[0])&(self.y>=lo[1])&(self.y<hi[1]))
        if not len(cells):return np.empty(0,np.int32)
        rows=np.concatenate([self.order[self.offsets[c]:self.offsets[c+1]] for c in cells])
        # Half-open boxes prevent neighbouring cells duplicating boundary observations.
        return rows[(self.e[rows]>=b[0])&(self.e[rows]<b[2])&(self.n[rows]>=b[1])&(self.n[rows]<b[3])]
    def map(self,bbox,members=None,pixels=1000):
        started=time.monotonic();b=bounds(bbox)
        if not 100<=pixels<=3000:raise ValueError('Map width must be 100 through 3000 pixels')
        with self.lock:
            rows=self.rows(b);e=self.e[rows];n=self.n[rows]
            matched=np.ones(len(rows),bool) if members is None else np.isin(rows,members,assume_unique=True)
            total=dict(views=len(rows),matches=int(matched.sum()))
            if not len(rows):return dict(bbox=b.tolist(),cell_m=0,mode='points',totals=total,items=[],scope=SCOPE,seconds=time.monotonic()-started)
            pointmode=len(rows)<=2000
            if pointmode:
                xy=np.column_stack((e,n));keys,inv=np.unique(xy,axis=0,return_inverse=True);cell=0
            else:
                # About three screen pixels per cell, capped at 256 across the
                # longest dimension. This resolves national variation without
                # unbounded response size: at most 257² aligned cells intersect
                # a viewport. The 1 km lookup is not an aggregation floor.
                raw=max(b[2]-b[0],b[3]-b[1])/max(32,min(256,pixels/3))
                decade=10**math.floor(math.log10(raw));cell=next(v*decade for v in (1,2,2.5,5,10) if v*decade>=raw)
                ix=np.floor(e/cell).astype(np.int64);iy=np.floor(n/cell).astype(np.int64)
                x0=int(ix.min());y0=int(iy.min());ny=int(iy.max())-y0+1
                packed=(ix-x0)*ny+(iy-y0);occupied=np.flatnonzero(np.bincount(packed))
                lookup=np.full(int(occupied[-1])+1,-1,np.int32);lookup[occupied]=np.arange(len(occupied))
                inv=lookup[packed];keys=np.column_stack((occupied//ny+x0,occupied%ny+y0))*cell
            count=len(keys);views=np.bincount(inv,minlength=count);hits=np.bincount(inv,weights=matched,minlength=count).astype(np.int64)
            support=np.bincount(inv,weights=self.meta.n_usable.to_numpy()[rows]/64,minlength=count)/views
            families=self.meta.family.to_numpy()[rows];sources=np.bincount(inv*5+families,minlength=count*5).reshape(count,5)
            items=[dict(e=float(keys[i,0]),n=float(keys[i,1]),views=int(views[i]),matches=int(hits[i]),rate=float(hits[i]/views[i]),mean_support=float(support[i]),source_counts=sources[i].tolist()) for i in range(count)]
            return dict(bbox=b.tolist(),cell_m=float(cell),mode='points' if pointmode else 'cells',totals=total,items=items,scope=SCOPE,denominator='All supported individual photographs in each visible cell portion; no interpolation or quality exclusion',boundary='Half-open viewport [west,east) × [south,north); edge cells contain only observations inside this viewport',seconds=time.monotonic()-started)
