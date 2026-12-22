#!/usr/bin/env python3
"""Small independent known answers for diagnostic-delivery verification."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np

import verify_multilevel_region_diagnostics_20261009 as V


def run():
    checks=0
    h,w=4,5
    groups={'cell_ids':np.array([0,0,3,5,8,11,17,19]),
            'source_codes':np.array([0,1,0,1,0,1,0,1]),
            'block_ids':np.array([31,31,32,33,32,33,34,34]),
            'count':np.array([2,3,4,1,2,5,2,6])}
    cells=np.arange(h*w);radius=np.arange(h*w)%3
    geometry=dict(H=h,W=w,cell_m=50.,family='adaptive',parameters=dict(min_count=3))
    weights=np.array([0.,.002,.002,0.,1.,0.,2.,0.])
    valid=V.availability(groups,geometry,cells,radius,weights)
    expected=[]
    for cell,r in zip(cells,radius):
        y,x=divmod(cell,w)
        expected.append(any(weight>0 and abs(int(c)//w-y)<=r and abs(int(c)%w-x)<=r
                            for c,weight in zip(groups['cell_ids'],weights)))
    np.testing.assert_array_equal(valid,expected);checks+=1
    geo_g=dict(geometry,family='gaussian',parameters=dict(bandwidth_m=35.,truncate=2.))
    vg=V.availability(groups,geo_g,cells,np.full(len(cells),-1),weights)
    r=int(2*35/50+.5)
    expected=[any(weight>0 and abs(int(c)//w-cell//w)<=r and abs(int(c)%w-cell%w)<=r
                  for c,weight in zip(groups['cell_ids'],weights)) for cell in cells]
    np.testing.assert_array_equal(vg,expected);checks+=1
    v=np.arange(len(groups['count'])*2112,dtype=float).reshape(-1,2112)/1000
    v[:,-1]=np.arange(len(v))**2
    sums=v*groups['count'][:,None]
    for geometry2 in [geometry,geo_g]:
        for cell,r in [(0,0),(7,2),(19,1)]:
            score,den,support=V.direct_probe(groups,sums,geometry2,cell,r,weights,axis_chunk=73)
            factors=[]
            for c,weight in zip(groups['cell_ids'],weights):
                dy,dx=int(c)//w-cell//w,int(c)%w-cell%w
                if geometry2['family']=='adaptive':factor=float(abs(dx)<=r and abs(dy)<=r)
                else:
                    sigma=.7;rr=int(2*sigma+.5)
                    factor=np.exp(-(dx*dx+dy*dy)/(2*sigma*sigma)) if abs(dx)<=rr and abs(dy)<=rr else 0.
                factors.append(factor*weight)
            mass=sum(f*c for f,c in zip(factors,groups['count']))
            if mass:
                expected=sum(f*s for f,s in zip(factors,sums))/mass
                np.testing.assert_allclose(score,expected,rtol=1e-12,atol=1e-12)
            else:assert np.isnan(score).all()
        checks+=1
    main=np.array([0,0,0,1,1,1]);other=np.array([1,1,0,0,0,0]);good=np.array([1,1,0,1,1,0],bool)
    np.testing.assert_array_equal(V.overlap_retention(main,other,good,2),[1,1,0,1,1,0]);checks+=1
    np.testing.assert_array_equal(V.overlap_retention(main,other,np.zeros(6,bool),2),np.zeros(6));checks+=1
    np.testing.assert_allclose(V.regional_means(np.array([1.,0.,1.,0.,1.,0.]),main,2),[2/3,1/3]);checks+=1
    first=np.stack([np.arange(2112.),np.arange(2112.),np.ones(2112),np.full(2112,np.nan)])
    second=np.stack([np.arange(2112.)*3+7,-np.arange(2112.),np.arange(2112.),np.arange(2112.)])
    corr=V.raw_profile_correlation(first,second)
    np.testing.assert_allclose(corr[:2],[1,-1],rtol=1e-12);assert np.isnan(corr[2:]).all();checks+=1
    for city in [False,True]:
        variants=list(V.expected_variants(groups,city));assert len(variants)==24
        boot=[weights for name,_,weights in variants if name.startswith('bootstrap_')]
        assert len(boot)==20
        for weight in boot:
            assert weight[0]==weight[1] and weight[2]==weight[4] and weight[3]==weight[5] and weight[6]==weight[7]
            if city:assert np.all(weight>0)
            else:assert np.all(weight==np.floor(weight))
        equal=next(weights for name,_,weights in variants if name=='equal_sources')
        source_mass=[sum(equal[groups['source_codes']==s]*groups['count'][groups['source_codes']==s]) for s in [0,1]]
        np.testing.assert_allclose(source_mass,[groups['count'].sum()/2]*2,rtol=1e-12)
        checks+=1
    children=np.array([[0,1],[2,3],[4,5]]);distances=np.array([1.,1.,3.])
    V.check_tree(children,distances,4)
    V.check_cuts(children,4,np.array([2,3]),np.array([[0,0,1,1],[0,0,1,2]]));checks+=1
    try:V.check_cuts(children,4,np.array([2]),np.array([[0,1,0,1]]))
    except AssertionError:pass
    else:raise AssertionError('Corrupt variant cuts were accepted')
    checks+=1
    print(json.dumps(dict(status='passed',checks=checks,
                         scope='bounded synthetic validity, weighted all-axis means, matching, reductions, block/source weights and corrupt-cut rejection')))


def integration(fixture):
    fixture=Path(fixture).resolve()
    smoke=json.loads((fixture/'SMOKE_VERIFIED.json').read_text())
    ready=json.loads((fixture/'READY.json').read_text())
    assert smoke['complete'] and ready['fixture'] and ready['model'].startswith('synthetic-')
    original_model=V.MODEL;V.MODEL=ready['model']
    try:
        level=fixture/'regions/national/adaptive_00002'
        result=V.verify(level,fixture,force=True)
        assert result['complete'] and len(result['verified_variants'])==24
        assert V.verify(level,fixture)['resume_fingerprint']==result['resume_fingerprint']
        # A modified payload with deliberately updated checksum records must
        # still fail the independent numerical agreement calculation.
        with tempfile.TemporaryDirectory(prefix='diagnostic-verifier-corruption-') as temporary:
            clone=Path(temporary)/'fixture';shutil.copytree(fixture,clone)
            altered=clone/'regions/national/adaptive_00002'
            variant=altered/'diagnostics_v2/bootstrap_00.npz'
            with np.load(variant,allow_pickle=False) as z:arrays={name:z[name] for name in z.files}
            arrays['agreement']=arrays['agreement'].copy();arrays['agreement'][0,0]=1-arrays['agreement'][0,0]
            np.savez(variant,**arrays)
            checkpoint=variant.with_suffix('.checkpoint.json');record=json.loads(checkpoint.read_text())
            record['file']=dict(bytes=variant.stat().st_size,sha256=V.sha(variant));V.savej(checkpoint,record)
            receipt_path=altered/'DIAGNOSTICS.json';receipt=json.loads(receipt_path.read_text())
            for relative in receipt['outputs']:
                p=altered/relative;receipt['outputs'][relative]=dict(bytes=p.stat().st_size,sha256=V.sha(p))
            V.savej(receipt_path,receipt)
            try:V.verify(altered,clone,force=True)
            except AssertionError as error:
                assert 'Arrays are not equal' in str(error),str(error)
            else:raise AssertionError('Corrupt but rehashed retention was accepted')
        print(json.dumps(dict(status='passed',integration='24 retained variants, direct 2112-axis probes, both halves, tables, checkpoint resume and corrupt rehashed agreement rejection',fixture=str(fixture))))
    finally:V.MODEL=original_model


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fixture',type=Path);args=parser.parse_args()
    run()
    if args.fixture:integration(args.fixture)
