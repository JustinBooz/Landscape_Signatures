#!/usr/bin/env python3
"""Bounded known-answer checks, no production inputs or outputs."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from sklearn.metrics import adjusted_rand_score

from multilevel_region_engine_20261009 import (
    GroupData, adaptive_field, gaussian_field, grid_adjacency,
    ward_hierarchy, cut_children, DisconnectedSupportError,
)


def check(backend='cpu'):
    rng = np.random.default_rng(209)
    H, W, D = 9, 13, 11
    cell = np.array([0,0,3,5,19,30,30,47,53,53,58,66,81,88,97,104,116])
    src = np.array([0,1,0,1,0,0,1,0,0,1,1,1,0,1,1,0,0])
    count = rng.integers(1,7,len(cell)).astype(float)
    means = rng.normal(size=(len(cell),D))
    data = GroupData(cell,src,count,means*count[:,None],H,W,50.,2600000.,1200000.)
    total_checks = 0
    for weights in (np.ones(len(cell)), np.full(len(cell),.0003), (src==0).astype(float)):
        primary = adaptive_field(data, 9, 4, [0,1,2,4], axis_chunk=3, backend=backend)
        variant = adaptive_field(data, 9, 4, [0,1,2,4], weights=weights,
                                 fixed_radii=primary, axis_chunk=4, backend=backend)
        for index,(flat,radius) in enumerate(zip(primary.cells,primary.radius_cells)):
            y,x = divmod(int(flat),W)
            nearby = ((np.abs(cell//W-y)<=radius)&(np.abs(cell%W-x)<=radius))
            mass = np.sum(count[nearby]*weights[nearby])
            assert np.isclose(variant.denominator[index],mass,rtol=1e-12,atol=1e-12)
            if mass:
                ref = np.sum(data.sums[nearby]*weights[nearby,None],axis=0)/mass
                np.testing.assert_allclose(variant.values[index],ref,rtol=2e-6,atol=2e-6)
            else:
                assert np.isnan(variant.values[index]).all()
            # Independently verify smallest qualifying primary radius.
            eligible = [r for r in [0,1,2,4]
                        if count[(np.abs(cell//W-y)<=r)&(np.abs(cell%W-x)<=r)].sum()>=9]
            assert int(radius)==eligible[0]
        total_checks += 1
    empty = adaptive_field(data,1e9,4,[0,1,2,4],axis_chunk=4,backend=backend)
    assert empty.values.shape==(0,D)
    total_checks += 1
    zero = adaptive_field(data,9,4,[0,1,2,4],weights=np.zeros(len(cell)),
                          fixed_radii=primary,backend=backend,axis_chunk=4)
    assert np.isnan(zero.values).all() and np.all(zero.denominator==0)
    total_checks += 1
    mask = np.zeros((H,W),bool);mask[2:-2,3:-3]=True
    cropped = adaptive_field(data,9,4,[0,1,2,4],analysis_mask=mask,backend=backend,axis_chunk=4)
    assert np.all(mask.ravel()[cropped.cells])
    compare = np.isin(primary.cells,cropped.cells)
    np.testing.assert_allclose(cropped.values,primary.values[compare],atol=1e-6)
    np.testing.assert_array_equal(cropped.radius_cells,primary.radius_cells[compare])
    total_checks += 1
    with tempfile.TemporaryDirectory() as temp:
        disk = adaptive_field(data,9,4,[0,1,2,4],out=Path(temp)/'f.npy',axis_chunk=2,backend=backend)
        assert isinstance(disk.values,np.memmap)
        np.testing.assert_allclose(np.load(Path(temp)/'f.npy'),primary.values,atol=1e-6)
    total_checks += 1
    weights = rng.uniform(.05,.95,len(cell))
    for sigma in (.2,.85,3.,12.):
        g = gaussian_field(data,sigma*50,weights=weights,min_support=.5,axis_chunk=4,backend=backend)
        c = np.zeros((H,W));s = np.zeros((H,W,D))
        for i,flat in enumerate(cell):
            y,x=divmod(flat,W);c[y,x]+=count[i]*weights[i];s[y,x]+=data.sums[i]*weights[i]
        den=ndimage.gaussian_filter(c,sigma,mode='constant',truncate=4.)
        num=ndimage.gaussian_filter(s,(sigma,sigma,0),mode='constant',truncate=4.)
        np.testing.assert_allclose(g.values,num.reshape(-1,D)[g.cells]/den.ravel()[g.cells,None],
                                   rtol=3e-6,atol=3e-6)
        np.testing.assert_allclose(g.support,den.ravel()[g.cells]*2*np.pi*sigma*sigma,
                                   rtol=1e-12,atol=1e-12)
        total_checks += 1
    missing = gaussian_field(data,25,weights=np.zeros(len(cell)),selected_cells=g.cells,
                             axis_chunk=4,backend=backend)
    assert np.isnan(missing.values).all() and np.all(missing.support==0)
    total_checks += 1

    # Full dimensional geometry, spatial contiguity, exact hierarchy cuts.
    h,w=8,10;cells=np.arange(h*w);left=cells%w < w//2
    x=rng.normal(0,.005,size=(h*w,19));x[:,-1]+=left*100
    tree=ward_hierarchy(x,cells,h,w,cell_m=50)
    cuts=cut_children(tree.children,len(cells),[1,2,3,9,len(cells)])
    assert adjusted_rand_score(left,cuts[2])==1
    graph=grid_adjacency(cells,h,w)
    for k,labels in cuts.items():
        assert len(np.unique(labels))==k
        for lab in range(k):
            ix=labels==lab
            assert sparse.csgraph.connected_components(graph[ix][:,ix],directed=False)[0]==1
    assert tree.children.shape==(len(cells)-1,2) and tree.distances.shape==(len(cells)-1,)
    assert tree.components_before==1 and tree.bridges==[]
    total_checks += 1
    fragment=np.array([0,1,2,26,27,28])
    try:
        ward_hierarchy(rng.normal(size=(6,7)),fragment,4,10,cell_m=50)
    except DisconnectedSupportError as e:
        assert e.components==2 and sorted(e.component_sizes)==[3,3]
    else:
        raise AssertionError('Disconnected city support was silently bridged')
    joined=ward_hierarchy(rng.normal(size=(6,7)),fragment,4,10,cell_m=50,
                          bridge_mode='nearest_largest')
    assert joined.components_before==2 and len(joined.bridges)==1
    bridge=joined.bridges[0]
    assert {bridge['from_cell'],bridge['to_cell']}=={2,26}
    assert np.isclose(bridge['distance_m'],np.sqrt(20)*50)
    total_checks += 1
    singleton=ward_hierarchy(np.array([[1.,2.]]),np.array([0]),1,1)
    assert cut_children(singleton.children,1,[1])[1].tolist()==[0]
    total_checks += 1
    return dict(status='passed',backend=backend,checks=total_checks,
                features_tested='all supplied coordinates; varying chunk boundaries',
                scope='small synthetic known answers; no scientific results')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--backend',default='cpu');args=p.parse_args()
    print(json.dumps(check(args.backend),indent=2))
