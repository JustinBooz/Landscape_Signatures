#!/usr/bin/env python3
"""Full-reference geographic coverage curves; no fitted or thresholded similarity score."""
from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from numba import njit, prange, set_num_threads
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import direct_recurrence_20261013 as strength

OUT = strength.DISK/'direct_recurrence_breadth_20261013'
REG = strength.ROOT/'v2/direct_recurrence_breadth_registration_20261013.md'
H = np.array([500., 2000., 5000.])
SEPARATION = 50000.
SEED = 20261013
ANCHORS = 4096


@njit(parallel=True, cache=True)
def scatter_minimum(current, distances, reference_ok, anchor_ok, reference_index,
                    anchor_index, spatial_squared, radii_squared):
    for qi in prange(len(distances)):
        for j in range(len(reference_index)):
            ri = reference_index[j]; ai = anchor_index[j]
            if reference_ok[qi, ri] and anchor_ok[qi, ai]:
                d = distances[qi, ri]
                for hi in range(len(radii_squared)):
                    if spatial_squared[j] <= radii_squared[hi] and d < current[qi, hi, ai]:
                        current[qi, hi, ai] = d


def update(current, qx, qm, x, meta, anchors, *, radii=H, separation=SEPARATION, tree=None):
    if not len(meta):
        return 0
    qxy=qm[['capture_e','capture_n']].to_numpy(np.float64)
    xy=meta[['capture_e','capture_n']].to_numpy(np.float64)
    qids=qm.capture_id.to_numpy(); ids=meta.capture_id.to_numpy()
    qgroups=qm.group_id.to_numpy(); groups=meta.group_id.to_numpy()
    reference_ok=(qids[:,None]!=ids[None,:]) & ~((qgroups[:,None]>=0)&(groups[None,:]>=0)&(qgroups[:,None]==groups[None,:]))
    reference_ok &= cdist(qxy,xy,'sqeuclidean') >= separation**2
    anchor_ok=cdist(qxy,anchors,'sqeuclidean') >= separation**2
    if tree is None:
        tree=cKDTree(anchors)
    balls=tree.query_ball_point(xy,float(np.max(radii)),return_sorted=True,workers=1)
    lengths=np.fromiter((len(v) for v in balls),dtype=np.int64,count=len(balls))
    if not lengths.sum():
        return 0
    ri=np.repeat(np.arange(len(meta),dtype=np.int64),lengths)
    ai=np.concatenate([np.asarray(v,dtype=np.int64) for v in balls if len(v)])
    spatial=np.square(xy[ri]-anchors[ai]).sum(axis=1)
    distances=strength.pair_distances(qx,x)
    scatter_minimum(current,distances,reference_ok,anchor_ok,ri,ai,spatial,np.square(radii))
    return len(ri)


def brute(qx,qm,x,meta,anchors,radii,separation):
    out=np.full((len(qx),len(radii),len(anchors)),np.inf)
    dd=cdist(np.asarray(qx,np.float64),np.asarray(x,np.float64),'sqeuclidean')
    for qi,q in enumerate(qm.itertuples(index=False)):
        for ai,anchor in enumerate(anchors):
            if np.hypot(q.capture_e-anchor[0],q.capture_n-anchor[1]) < separation:
                continue
            for j,r in enumerate(meta.itertuples(index=False)):
                if q.capture_id==r.capture_id or (q.group_id>=0 and r.group_id>=0 and q.group_id==r.group_id):
                    continue
                if np.hypot(q.capture_e-r.capture_e,q.capture_n-r.capture_n) < separation:
                    continue
                for hi,h in enumerate(radii):
                    if np.hypot(anchor[0]-r.capture_e,anchor[1]-r.capture_n)<=h:
                        out[qi,hi,ai]=min(out[qi,hi,ai],dd[qi,j])
    return out


def self_test():
    from check_direct_recurrence_20261013 import metadata
    rng=np.random.default_rng(SEED)
    qm=metadata([100,101,102],[0,12000,300000],[9,-1,11])
    meta=metadata(list(range(100,120)),np.arange(20)*11000,[9,-1,11]+list(range(12,29)))
    qx=rng.normal(size=(3,2112));x=rng.normal(size=(20,2112))
    anchors=np.column_stack([np.array([0,49999,50000,51000,110000,150000,600000]),np.zeros(7)])
    shape=(3,len(H),len(anchors));actual=np.full(shape,np.inf)
    update(actual,qx,qm,x,meta,anchors)
    expected=brute(qx,qm,x,meta,anchors,H,SEPARATION)
    np.testing.assert_allclose(actual,expected,atol=2e-11,rtol=2e-12)
    duplicate=np.full(shape,np.inf)
    update(duplicate,qx,qm,np.vstack([x,x]),pd.concat([meta,meta],ignore_index=True),anchors)
    np.testing.assert_array_equal(duplicate,actual)
    assert np.isinf(actual[:2,:,0]).all() and np.isinf(actual[:,:,-1]).all()
    assert np.all(actual[:,1:]<=actual[:,:-1])
    untouched=np.full(shape,np.inf)
    update(untouched,qx,qm,x[:0],meta.iloc[:0],anchors)
    assert np.isinf(untouched).all()
    chunked=np.full(shape,np.inf)
    for lo,hi in [(7,20),(0,7)]:
        update(chunked,qx,qm,x[lo:hi],meta.iloc[lo:hi],anchors)
    np.testing.assert_array_equal(chunked,actual)
    # Exact 50-km exclusion boundary and 500-m footprint boundary both qualify.
    q=metadata([1],[0],[1]);m=metadata([2],[50000],[2]);z=np.zeros((1,2112))
    boundary=np.array([[50500.,0.],[49999.,0.],[51000.,0.]])
    a=np.full((1,3,3),np.inf);update(a,z,q,z,m,boundary)
    assert a[0,0,0]==0 and np.isinf(a[:,:,1]).all() and np.isinf(a[0,0,2]) and a[0,1,2]==0
    finite=np.isfinite(actual)
    return dict(passed=True,full_coordinates=2112,
        maximum_squared_distance_error=float(np.max(np.abs(actual[finite]-expected[finite]),initial=0)),
        checks=['independent brute-force incidence and scipy cdist','self and known group exclusions',
                'reference and anchor geographic exclusion','distance and footprint boundaries',
                'duplicate invariance','empty block and unsupported anchors','nested footprint radii',
                'block-order and chunk invariance'])


def prepare(out,main):
    out.mkdir(parents=True,exist_ok=True)
    result=strength.read(main/'RESULTS.json')
    if not result['complete']:
        raise ValueError('Main strength pass must finish first')
    if strength.sha(main/'INPUTS.json')!=result['inputs_sha256'] or strength.sha(main/'RESULTS.npz')!=result['results_sha256']:
        raise ValueError('Completed strength binding changed')
    main_inputs=strength.read(main/'INPUTS.json')
    if strength.sha(strength.PLAN)!=main_inputs['plan_sha256'] or strength.sha(strength.__file__)!=main_inputs['producer_sha256']:
        raise ValueError('Completed strength plan or producer changed')
    qb=strength.read(main/'QUERY_BINDING.json')
    for file,key in [('queries.parquet','query_meta_sha256'),('queries.npy','query_profiles_sha256')]:
        if strength.sha(main/file)!=qb[key]:raise ValueError('Main query cache changed')
    identity=dict(schema='direct-recurrence-breadth-input-v1',main_result_sha256=strength.sha(main/'RESULTS.json'),
        main_inputs_sha256=strength.sha(main/'INPUTS.json'),plan_sha256=strength.sha(strength.PLAN),
        producer_sha256=strength.sha(__file__),strength_producer_sha256=strength.sha(strength.__file__),
        registration_sha256=strength.sha(REG),polygon_sha256=strength.sha(strength.FIT/'swiss_support.geojson'),
        seed=SEED,anchors=ANCHORS,radii_m=H.tolist(),separation_m=SEPARATION,random_queries=32,gallery_queries=16)
    if (out/'INPUTS.json').exists():
        if strength.read(out/'INPUTS.json')!=identity:raise ValueError('Different breadth generation')
        bound=strength.read(out/'QUERY_BINDING.json')
        for name,digest in bound.items():
            if strength.sha(out/name)!=digest:raise ValueError('Prepared breadth cache changed')
        return
    meta=pd.read_parquet(main/'queries.parquet');profiles=np.load(main/'queries.npy')
    chosen=[]
    for field,n in [('query_random',32),('query_gallery',16)]:
        rows=np.flatnonzero(meta[field].to_numpy())
        rank=np.argsort(strength.hashed(meta.capture_id.to_numpy()[rows]^np.int64(SEED)))
        chosen.extend(rows[rank[:n]])
    ix=np.array(sorted(set(chosen)),dtype=np.int64)
    meta.iloc[ix].to_parquet(out/'queries.parquet',index=False)
    np.save(out/'queries.npy',profiles[ix])
    rng=np.random.default_rng(SEED);poly=strength.polygon();west,south,east,north=poly.bounds
    anchors=[];count=0
    while count<ANCHORS:
        xy=rng.uniform([west,south],[east,north],size=(8192,2))
        keep=xy[shapely.intersects_xy(poly,xy[:,0],xy[:,1])]
        anchors.append(keep);count+=len(keep)
    xy=np.concatenate(anchors)[:ANCHORS];np.save(out/'anchors.npy',xy)
    strength.write(out/'QUERY_BINDING.json',{name:strength.sha(out/name) for name in ['queries.parquet','queries.npy','anchors.npy']})
    strength.write(out/'INPUTS.json',identity)


def finish(out,meta,anchors,minima,total,inside):
    qxy=meta[['capture_e','capture_n']].to_numpy(np.float64)
    eligible_anchor=cdist(qxy,anchors,'sqeuclidean')>=SEPARATION**2
    assert not np.isfinite(minima[~np.broadcast_to(eligible_anchor[:,None,:],minima.shape)]).any()
    assert np.all(minima[:,1:]<=minima[:,:-1])
    tmp=out/'RESULTS.npz.tmp'
    with tmp.open('wb') as f:
        np.savez_compressed(f,query_capture_id=meta.capture_id.to_numpy(),anchors=anchors,radii_m=H,
            separation_m=SEPARATION,minimum_distance_squared=minima,eligible_anchor=eligible_anchor)
    tmp.replace(out/'RESULTS.npz')
    rows=[]
    for qi,qid in enumerate(meta.capture_id):
        items=[]
        for hi,h in enumerate(H):
            values=np.sqrt(minima[qi,hi]);finite=values[np.isfinite(values)]
            halves=[np.sort(values[k::2][np.isfinite(values[k::2])]) for k in [0,1]]
            gap=None
            if len(halves[0]) and len(halves[1]):
                grid=np.unique(np.r_[halves[0],halves[1]])
                gap=float(np.max(np.abs(np.searchsorted(halves[0],grid,side='right')/len(halves[0])-np.searchsorted(halves[1],grid,side='right')/len(halves[1]))))
            items.append(dict(footprint_m=float(h),eligible_anchors=int(eligible_anchor[qi].sum()),supported_anchors=len(finite),
                unsupported_anchors=int(eligible_anchor[qi].sum()-len(finite)),half_supported_counts=[len(v) for v in halves],
                half_ecdf_maximum_difference=gap,distance_quantiles=np.quantile(finite,[0,.1,.5,.9,1]).tolist() if len(finite) else None))
        rows.append(dict(capture_id=int(qid),footprints=items))
    strength.write(out/'RESULTS.json',dict(schema='direct-recurrence-breadth-v1',complete=True,queries=len(meta),anchors=len(anchors),
        source_captures=total,inside_reference_captures=inside,inputs_sha256=strength.sha(out/'INPUTS.json'),
        results_sha256=strength.sha(out/'RESULTS.npz'),summaries=rows,
        estimand='CDF of native visual-distance minima over uniformly sampled Swiss integration points with eligible photographic support; separation is at least 50 km from query.',
        scope='Bounded query panel; h specifies photographed geographic footprint, not a semantic boundary. Half-panel differences are numerical diagnostics, not calibrated confidence intervals.'))


def run(out,main,threads,block):
    prepare(out,main);plan=strength.read(strength.PLAN);b=plan['binding']
    if b['model']!=strength.read(main/'INPUTS.json')['model'] or b['axes']!=2112:raise ValueError('Wrong native model')
    s=Path(b['metadata']).stat()
    if s.st_size!=b['metadata_identity']['bytes'] or s.st_mtime_ns!=b['metadata_identity']['mtime_ns']:raise ValueError('Metadata changed')
    # Recheck even already processed sources when resuming a cumulative checkpoint.
    for source in b['shards']:
        for key,identity_key in [('mean','mean_identity'),('shard','shard_identity')]:
            st=Path(source[key]).stat()
            if st.st_size!=source[identity_key]['bytes'] or st.st_mtime_ns!=source[identity_key]['mtime_ns']:
                raise ValueError('Verified source changed before resume')
    qm=pd.read_parquet(out/'queries.parquet');qx=np.load(out/'queries.npy').astype(np.float64);anchors=np.load(out/'anchors.npy')
    tree=cKDTree(anchors);meta=pd.read_parquet(b['metadata'],columns=strength.COLS).set_index('capture_id',drop=False)
    minima=np.full((len(qm),len(H),len(anchors)),np.inf);total=inside_total=0;start=0
    receipts=out/'parts';receipts.mkdir(exist_ok=True)
    completed=sorted(receipts.glob('*.json'))
    if completed:
        last=strength.read(completed[-1]);state=out/last['state_file']
        if last['inputs_sha256']!=strength.sha(out/'INPUTS.json') or strength.sha(state)!=last['state_sha256']:raise ValueError('State binding changed')
        with np.load(state) as z:minima=z['minimum_distance_squared']
        start=last['shard']+1;total=last['source_captures'];inside_total=last['inside_reference_captures']
        if [int(p.stem) for p in completed]!=list(range(start)):raise ValueError('Missing checkpoint receipt')
    poly=strength.polygon();began=time.monotonic()
    for si,s in enumerate(b['shards']):
        if si<start:continue
        main_receipt=strength.read(main/'parts'/f'{si:03d}.json')
        if main_receipt['inputs_sha256']!=strength.sha(main/'INPUTS.json') or main_receipt['source_mean_sha256']!=s['mean_sha256']:
            raise ValueError('Completed source verification is not bound')
        if strength.sha(main/'parts'/f'{si:03d}.npz')!=main_receipt['output_sha256']:raise ValueError('Strength part changed')
        for key,identity_key in [('mean','mean_identity'),('shard','shard_identity')]:
            st=Path(s[key]).stat()
            if st.st_size!=s[identity_key]['bytes'] or st.st_mtime_ns!=s[identity_key]['mtime_ns']:raise ValueError('Verified source changed')
        with np.load(s['shard']) as z:ids=z['capture_id']
        assert np.all(np.diff(ids)>0)
        m=meta.loc[ids];keep=shapely.intersects_xy(poly,m.capture_e.to_numpy(),m.capture_n.to_numpy())
        assert int(keep.sum())==main_receipt['inside'] and len(ids)==main_receipt['rows']
        x=np.load(s['mean'],mmap_mode='r');assert x.shape==(len(ids),2112) and x.dtype==np.float32
        incidences=0;t=time.monotonic()
        for lo in range(0,len(ids),block):
            ix=np.arange(lo,min(len(ids),lo+block));ix=ix[keep[ix]]
            if not len(ix):continue
            xx=np.asarray(x[ix],np.float64)
            if not np.isfinite(xx).all():raise ValueError('Nonfinite profile')
            incidences+=update(minima,qx,qm,xx,m.iloc[ix],anchors,tree=tree)
        total+=len(ids);inside_total+=int(keep.sum())
        name=f'state_{si:03d}.npz';target=out/name;tmp=out/(name+'.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,minimum_distance_squared=minima)
        tmp.replace(target)
        strength.write(receipts/f'{si:03d}.json',dict(shard=si,inputs_sha256=strength.sha(out/'INPUTS.json'),state_file=name,
            state_sha256=strength.sha(target),source_captures=total,inside_reference_captures=inside_total,
            main_receipt_sha256=strength.sha(main/'parts'/f'{si:03d}.json'),incidences=incidences,seconds=time.monotonic()-t))
        if si>=2:(out/f'state_{si-2:03d}.npz').unlink(missing_ok=True)
        strength.log('breadth_shard',shard=si+1,total=len(b['shards']),seconds=time.monotonic()-t,elapsed=time.monotonic()-began)
    assert total==b['observed_captures'] and inside_total==strength.read(main/'RESULTS.json')['inside_captures']
    finish(out,qm,anchors,minima,total,inside_total)
    strength.log('breadth_complete',output=str(out),queries=len(qm),seconds=time.monotonic()-began)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);p.add_argument('--strength-output',type=Path,default=strength.OUT)
    p.add_argument('--threads',type=int,default=12);p.add_argument('--block',type=int,default=8192);p.add_argument('--test-only',action='store_true');a=p.parse_args()
    set_num_threads(a.threads)
    with threadpool_limits(limits=a.threads):
        check=self_test();a.output.mkdir(parents=True,exist_ok=True)
        strength.write(a.output/'KNOWN_ANSWERS.json',dict(producer_sha256=strength.sha(__file__),**check))
        print(json.dumps(check),flush=True)
        if not a.test_only:run(a.output,a.strength_output,a.threads,a.block)


if __name__=='__main__':main()
