#!/usr/bin/env python
"""Blocked support/concentration extension of frozen geographic comparisons."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import argparse
import importlib.util
import json
import resource
import time
import numpy as np
import pandas as pd
from numba import njit
from replicate_atom_geography import identity, generation_key, atomic_json, verify_products, ROOT, SPEC, REPO

REGISTRATION = REPO / 'v2/atom_evidence_extension_prereg.md'
OUT = ROOT / 'all_atom_support'
SCORER = REPO / 'scripts/one_off/replicate_atom_geography.py'
PANEL = ROOT / 'panel_support_audit'
SEASONS = ['DJF','MAM','JJA','SON']


@njit(cache=True)
def accumulate(A, B, p, q, w):
    n,m=A.shape
    moments=np.zeros((5,m),np.float64)  # G, EA, EB, positive, negative
    center=np.zeros((n,m),np.float64)
    incident=np.zeros((n,m),np.float64)
    for i in range(len(p)):
        u,v=p[i],q[i]
        weight=.5*w[i]
        for j in range(m):
            da=A[u,j]-A[v,j];db=B[u,j]-B[v,j]
            signed=weight*da*db;mass=abs(signed)
            moments[0,j]+=signed
            moments[1,j]+=weight*da*da
            moments[2,j]+=weight*db*db
            if signed>0: moments[3,j]+=signed
            else: moments[4,j]-=signed
            center[u,j]+=mass
            incident[u,j]+=mass;incident[v,j]+=mass
    return moments,center,incident


def calculate(A,B,pairs,cell_ids):
    p,q,w=(pairs[k] for k in ('center','neighbor','weight'))
    assert A.shape==B.shape and np.isfinite(A).all() and np.isfinite(B).all()
    assert (A>=0).all() and (B>=0).all()
    assert len(p)>0 and len(p)==len(q)==len(w) and np.isfinite(w).all() and np.all(w>0) and np.isclose(w.sum(),1)
    assert np.issubdtype(p.dtype,np.integer) and np.issubdtype(q.dtype,np.integer)
    assert p.min()>=0 and q.min()>=0 and p.max()<len(A) and q.max()<len(A)
    assert len(cell_ids)==len(A) and len(np.unique(cell_ids))==len(cell_ids)
    moments,center,incident=accumulate(A,B,p,q,w)
    m=A.shape[1];total=center.sum(0)
    den=np.sqrt(moments[1]*moments[2])
    ratio=lambda a,b:np.divide(a,b,out=np.full(m,np.nan),where=b>0)
    strongest=np.argmax(incident,axis=0)
    top=incident[strongest,np.arange(m)]
    result=dict(G=moments[0],energy_A=moments[1],energy_B=moments[2],
        agreement=ratio(moments[0],den),positive_mass=moments[3],negative_mass=moments[4],
        absolute_mass=total,top_center_share=ratio(center.max(0),total),
        top_cell_incident_share=ratio(top,total),
        center_mass_concentration_index=ratio(total**2,(center**2).sum(0)),
        endpoint_mass_concentration_index=ratio(4*total**2,(incident**2).sum(0)),
        top_cell_index=np.where(total>0,cell_ids[strongest],-1),
        nonzero_center_cells=(center>0).sum(0),nonzero_incident_cells=(incident>0).sum(0))
    endpoints=np.union1d(p,q)
    for prefix,rows in [('common',np.arange(len(A))),('endpoint',endpoints)]:
        aa,bb=A[rows]>0,B[rows]>0
        result.update({prefix+'_cells':np.full(m,len(rows),np.int64),
            prefix+'_active_A':aa.sum(0),prefix+'_active_B':bb.sum(0),
            prefix+'_active_both':(aa&bb).sum(0),prefix+'_active_either':(aa|bb).sum(0),
            prefix+'_observed_zero_both':(~aa&~bb).sum(0)})
    assert np.allclose(incident.sum(0),2*total,rtol=1e-12,atol=1e-30)
    assert np.allclose(moments[3]+moments[4],total,rtol=1e-12,atol=1e-30)
    return result


def battery():
    receipt=json.loads((PANEL/'complete.json').read_text())
    pinned=next(x for x in receipt['inputs'] if x['path']==str(PANEL/'audit.py'))
    assert identity(PANEL/'audit.py')==pinned,'Fixed-panel oracle code changed'
    spec=importlib.util.spec_from_file_location('fixed_panel_audit',PANEL/'audit.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    checks=list(old.battery()['tests'])
    rng=np.random.default_rng(20260923)
    A=rng.random((19,7));B=rng.random((19,7));A[:,0]=0;B[:,1]=1
    A[:,2]=0;B[:,2]=0;A[3,2]=2;B[3,2]=2
    p=np.repeat(np.arange(19),2);q=(p+np.tile([1,3],19))%19;w=np.ones(len(p))/len(p)
    pairs=dict(center=p,neighbor=q,weight=w)
    actual=calculate(A,B,pairs,np.arange(19))
    for j in range(7):
        M,C,E,I=old.moments_and_mass(A[:,j],B[:,j],p,q,w)
        for k in ('G','energy_A','energy_B','positive_mass','negative_mass'):
            assert np.isclose(actual[k][j],M[k],rtol=1e-12,atol=1e-30)
        if C.sum():
            assert np.isclose(actual['top_cell_incident_share'][j],I.max()/C.sum())
            assert np.isclose(actual['center_mass_concentration_index'][j],old.concentration(C)['inverse_herfindahl_concentration_index'])
            assert np.isclose(actual['endpoint_mass_concentration_index'][j],old.concentration(E)['inverse_herfindahl_concentration_index'])
        else: assert np.isnan(actual['top_cell_incident_share'][j]) and actual['top_cell_index'][j]==-1
    checks.append('independent dense oracle for moments and concentration on sparse/constant/hotspot columns')
    assert np.isclose(actual['top_cell_incident_share'][2],1)
    checks.append('one hotspot reaches all incident mass despite multiple centers')
    chunks=[calculate(A[:,z],B[:,z],pairs,np.arange(19)) for z in (slice(0,3),slice(3,7))]
    for k in actual: assert np.allclose(actual[k],np.concatenate([x[k] for x in chunks]),equal_nan=True)
    checks.append('atom-block invariance including undefined columns')
    for key,value in [('center',np.full(len(p),-1)),('neighbor',np.full(len(p),len(A))),('weight',np.full(len(p),np.nan))]:
        try: calculate(A,B,{**pairs,key:value},np.arange(19))
        except AssertionError: pass
        else: raise AssertionError('Invalid pair design accepted: '+key)
    checks.append('invalid pair bounds and nonfinite weights refused before compiled access')
    return dict(status='PASS',checks=len(checks),tests=checks)


def run(seasons,block_size,pilot):
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    cert=battery()
    mr,pr=ROOT/'metadata/complete.json',ROOT/'pairs/complete.json'
    verify_products(mr);pair_receipt=verify_products(pr)
    assert pair_receipt['key']==generation_key(SCORER,SPEC,mr)
    cells=pd.read_parquet(ROOT/'metadata/cells.parquet').sort_values('cell_index')
    n=len(cells);assert np.array_equal(cells.cell_index,np.arange(n))
    panel=verify_products(PANEL/'complete.json')
    panel_rows=json.loads((PANEL/'summary.json').read_text())['atoms']
    products=[]
    for si in seasons:
        season=SEASONS[si];fr=ROOT/f'fields/{season}.complete.json'
        field_receipt=verify_products(fr)
        assert field_receipt['metadata_receipt']==identity(mr) and field_receipt['registration']==identity(SPEC)
        groups=pd.read_parquet(ROOT/f'fields/{season}.groups.parquet')
        field=np.load(ROOT/f'fields/{season}.npy',mmap_mode='r')
        ids=groups.field_group.to_numpy();ci=groups.cell_index.to_numpy()
        assert field.shape==(len(groups),32768) and np.all(np.diff(ids)>0)
        assert np.array_equal(ids,(2*si+groups.half.to_numpy())*n+ci)
        for threshold in (1,3):
            tag=f's{si}-c{threshold}-b0'
            sr=ROOT/f'scores/{tag}.complete.json';score=verify_products(sr)
            assert score['key']==generation_key(SCORER,SPEC,pr,fr)
            with np.load(ROOT/f'pairs/{tag}.npz') as z:pairs={k:z[k] for k in z.files}
            cc=pairs['cell_index']
            a=ci[(groups.half==0)&(groups.n_creators>=threshold)]
            b=ci[(groups.half==1)&(groups.n_creators>=threshold)]
            assert np.array_equal(cc,np.intersect1d(a,b))
            ra=np.searchsorted(ids,2*si*n+cc);rb=np.searchsorted(ids,(2*si+1)*n+cc)
            assert np.array_equal(ids[ra],2*si*n+cc) and np.array_equal(ids[rb],(2*si+1)*n+cc)
            expected=pd.read_parquet(ROOT/f'scores/{tag}.parquet').set_index('atom')
            key=generation_key(__file__,REGISTRATION,mr,pr,fr,sr,PANEL/'complete.json')
            dest=OUT/('pilot' if pilot else 'production')/tag;dest.mkdir(parents=True,exist_ok=True)
            blocks=sorted(set([0,1314//block_size,2615//block_size,2985//block_size,3077//block_size,2148//block_size,3496//block_size,13760//block_size,31096//block_size])) if pilot else range((32768+block_size-1)//block_size)
            for ib in blocks:
                lo=ib*block_size;hi=min(lo+block_size,32768)
                rp=dest/f'{lo:05d}-{hi:05d}.complete.json'
                if rp.exists():
                    r=verify_products(rp);assert r['key']==key
                    products.append(identity(rp));continue
                before=time.perf_counter()
                A=np.array(field[np.ix_(ra,np.arange(lo,hi))],np.float64,order='C')
                B=np.array(field[np.ix_(rb,np.arange(lo,hi))],np.float64,order='C')
                result=calculate(A,B,pairs,cc)
                for k in ('G','energy_A','energy_B','agreement'):
                    assert np.allclose(result[k],expected.loc[np.arange(lo,hi),k],rtol=1e-10,atol=1e-30,equal_nan=True),(tag,lo,k)
                for r in panel_rows:
                    if r['season']!=season or r['minimum_creators_each_half']!=threshold or not lo<=r['atom']<hi:continue
                    j=r['atom']-lo
                    for prefix,oldkey in [('common','common_support'),('endpoint','endpoint_support')]:
                        for k,v in r[oldkey].items():assert result[prefix+'_'+k][j]==v
                    target=r['top_incident_cells'][0]['incident_absolute_mass_share'] if r['top_incident_cells'] else np.nan
                    assert np.isclose(result['top_cell_incident_share'][j],target,rtol=1e-10,atol=1e-30,equal_nan=True)
                table=pd.DataFrame(result);table.insert(0,'atom',np.arange(lo,hi))
                table['season']=season;table['minimum_creators_each_half']=threshold
                top=table.top_cell_index.to_numpy();table['top_cell_id']=pd.array([int(cells.cell_id.iloc[x]) if x>=0 else None for x in top],dtype='Int64')
                target=dest/f'{lo:05d}-{hi:05d}.parquet';temp=target.with_suffix('.tmp.parquet')
                table.to_parquet(temp,index=False);temp.replace(target)
                atomic_json(rp,dict(key=key,outputs=[identity(target)],atom_start=lo,atom_stop=hi,seconds=time.perf_counter()-before))
                products.append(identity(rp))
                if pilot or ib%16==0:print(json.dumps(dict(tag=tag,atoms=[lo,hi],seconds=time.perf_counter()-before)),flush=True)
            # The mapped field remains open for the paired support condition.
            if 'A' in locals(): del A, B
        del field
    record=dict(complete=True,pilot=pilot,seasons=seasons,block_size=block_size,products=products,
        inputs=[identity(__file__),identity(REGISTRATION),identity(mr),identity(pr),identity(PANEL/'complete.json')],
        certificate=cert,seconds=time.perf_counter()-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        scope='Descriptive support/concentration; no semantic admission, independent sample size or uncertainty claim.')
    atomic_json(OUT/f'{"pilot" if pilot else "production"}-s{"-".join(map(str,seasons))}.complete.json',record)
    print(json.dumps({k:record[k] for k in ('complete','pilot','seasons','seconds','peak_rss_gib')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',action='store_true');p.add_argument('--pilot',action='store_true')
    p.add_argument('--seasons',nargs='+',type=int,choices=range(4),default=list(range(4)))
    p.add_argument('--block-size',type=int,default=128)
    args=p.parse_args()
    if args.test:print(json.dumps(battery(),indent=2))
    else:run(args.seasons,args.block_size,args.pilot)
