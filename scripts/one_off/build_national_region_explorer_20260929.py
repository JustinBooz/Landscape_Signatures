#!/usr/bin/env python3
"""Publish actual national Ward cuts as compact, borderless map assets.

The browser receives the stored labels for every K=2..200. Region colours are
means of the measured cell profiles in the fixed three-coordinate colour frame;
projection and averaging commute, so no new region fit is introduced.
"""
from pathlib import Path
import gzip
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import recolour_region_hierarchy_20260929 as C
import spatial_field_regions_adaptive as A
import spatial_field_regions as S

BASE=C.BASE
OUT=C.NATIONAL/'profile_colours'
ADAPT=BASE/'spatial_regions_adaptive'
LEVELS=(30,100,300,1000,3000,10000)
HLEVELS=(1,2,3,5,7,10,15,20,30,50)

def export_level(family,level,cells,ks,labels,field,shift,scale):
    assert np.array_equal(ks,np.arange(2,201))
    assert labels.shape==(199,len(cells))
    projected=np.asarray(field[cells],np.float64)-shift
    assert np.isfinite(projected).all()
    colour_rows=[]
    for row,k in zip(labels,ks):
        size=np.bincount(row,minlength=int(k))
        assert np.all(size>0)
        centroid=np.column_stack([np.bincount(row,weights=projected[:,d],minlength=int(k))/size for d in range(3)])
        rgb=C.colour_coordinates(centroid*scale)
        colour_rows.append(rgb.reshape(-1).tolist())
    payload=np.asarray([len(cells)],dtype='<u4').tobytes()+np.asarray(cells,dtype='<u4').tobytes()+np.asarray(labels,dtype='<u2').tobytes()
    name=f'{family}{level:05d}'
    with gzip.open(OUT/f'{name}.bin.gz','wb',compresslevel=6) as f:f.write(payload)
    (OUT/f'{name}.json').write_text(json.dumps(dict(palette=colour_rows),separators=(',',':')))
    assert (OUT/f'{name}.bin.gz').stat().st_size<25*1024*1024
    print(name,'cells',len(cells),'pack MB',round((OUT/f'{name}.bin.gz').stat().st_size/1e6,2),flush=True)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    frame=np.load(C.PUBLIC/'profile_colour_frame.npz')
    basis=np.asarray(frame['basis'],np.float64)
    mean=np.asarray(frame['mean'],np.float64)
    scale=float(frame['scale'])
    lam=np.sqrt(np.asarray(frame['lambda_first256'],np.float64))
    transform=lam[:,None]*basis.T
    shift=mean@basis.T

    # Adaptive national lattice: fixed 500 m spacing; n changes the local
    # estimation footprint, not the grid or the fitted Ward labels.
    an=np.load(ADAPT/'lattice_national.npz')
    ah,aw=int(an['H']),int(an['W'])
    ac=np.load(ADAPT/'store/count.npy',mmap_mode='r').reshape(ah,aw)
    asum=np.load(ADAPT/'store/sums.npy',mmap_mode='r')
    a3=(np.asarray(asum,dtype=np.float64)@transform).reshape(ah,aw,3)
    del asum
    for n in LEVELS:
        with np.load(ADAPT/f'national/n{n:05d}_labels.npz') as z:
            cells=z['cells'];ks=z['K'];labels=z['labels']
        f,rmap,_=A.adaptive_field(ac,a3,n,A.R_MAX_NAT)
        assert np.all(rmap[cells]>=0)
        export_level('n',n,cells,ks,labels,f,shift,scale)
    del a3

    # Original 1 km / 1,024-direction national hierarchy, projected only for
    # its colour display through the same first-256 coordinate frame.
    rn=np.load(C.NATIONAL/'fields/lattice.npz')
    rh,rw=int(rn['H']),int(rn['W'])
    rc=np.load(C.NATIONAL/'fields/count.npy',mmap_mode='r')
    rsum=np.load(C.NATIONAL/'fields/sums.npy',mmap_mode='r')
    r3=np.asarray(rsum[:,:256],np.float64)@transform
    del rsum
    for h in HLEVELS:
        with np.load(C.NATIONAL/f'regions/h{h:02d}_labels.npz') as z:
            cells=z['cells'];ks=z['K'];labels=z['labels']
        f,_=S.smooth(rc,r3,rh,rw,h)
        export_level('h',h,cells,ks,labels,f,shift,scale)
    method=dict(status='presentation of stored hierarchy cuts',grid_500m='256 direction adaptive hierarchy; support n is the minimum number of images in the smallest available square window',grid_1km='1024 direction Gaussian hierarchy; h is smoothing width in kilometres',cuts='Every saved cut K=2..200; no interpolation between cuts',colour='Mean measured region profile in the frozen 3-coordinate Oklab frame; no random label palette',imagery='swisstopo SWISSIMAGE WMS in EPSG:2056; visual orientation only',resolution='500 m national lattice or 1 km original lattice. Zooming changes display scale, not analytical resolution.')
    (OUT/'explorer_method.json').write_text(json.dumps(method,indent=2)+'\n')
    (OUT/'index.html').write_text((ROOT/'scripts/one_off/national_region_explorer_20260929.html').read_text())
    (OUT/'explorer.js').write_text((ROOT/'scripts/one_off/national_region_explorer_20260929.js').read_text())

if __name__=='__main__':run()
