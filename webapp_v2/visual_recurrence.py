"""Lossless public capture scores for native visual-tolerance recurrence.

Storage tiles and subpixel rendering overviews never define the scoring unit.
Each national row is retained, including unavailable out-of-domain captures.
"""
from pathlib import Path
import json
import gzip
import shutil
import time
import numpy as np
import pandas as pd
from plonk_homogeneity import sha, _binary, _json, _public_provenance

MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
METRIC='native-visual-tolerance-recurrence-v1'
BASE='/atlas/visual_recurrence/'
SOURCE=Path('/media/jubooz/DISK_4/visual_tolerance_recurrence_20261013')
CELLS=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/cells.parquet')
PALETTE=[[91,74,135],[147,126,153],[196,177,172],[233,207,141],[250,210,96]]


def read_source(source):
    receipt=json.loads((source/'NATIONAL.json').read_text())
    if not (receipt['complete'] and receipt['model']==MODEL and receipt['axes']==2112 and
            receipt['schema']=='visual-tolerance-recurrence-national-v1'):
        raise ValueError('Complete matching national recurrence required')
    n=receipt['captures']; arrays={}
    specs={'capture_id':('i8',()),'e':('f8',()),'n':('f8',()),'source_code':('i4',()),
           'group_id':('i8',()),'inside_domain':('?',()),'affinity':('f4',(7,3)),
           'ess':('f4',(7,3)),'se':('f4',(7,3)),'reference_count':('u4',(3,)),
           'geographic_rms':('f4',(7,))}
    for k,(dtype,shape) in specs.items():arrays[k]=np.empty((n,)+shape,dtype=dtype)
    at=0
    for record in receipt['files']:
        path=(source/record['file']).resolve()
        if not path.is_relative_to(source.resolve()) or sha(path)!=record['sha256']:
            raise ValueError('National score file binding differs')
        with np.load(path,allow_pickle=False) as z:
            rows=len(z['capture_id'])
            if rows!=record['rows']:raise ValueError('National shard length differs')
            for k in specs:
                if z[k].shape!=(rows,)+specs[k][1]:raise ValueError('Invalid column '+k)
                arrays[k][at:at+rows]=z[k]
            at+=rows
    if at!=n or len(np.unique(arrays['capture_id']))!=n:raise ValueError('Capture accounting differs')
    if np.any(arrays['capture_id']<0) or np.any(arrays['capture_id']>=2**53) or np.any(abs(arrays['group_id'])>=2**53):
        raise ValueError('Identifiers unsafe in browser')
    if not np.isfinite(arrays['e']).all() or not np.isfinite(arrays['n']).all():raise ValueError('Missing coordinates')
    good=arrays['inside_domain']; a=arrays['affinity']
    if good.sum()!=receipt['inside_domain_count'] or not np.isfinite(a[good]).all() or np.any((a[good]<0)|(a[good]>1)):
        raise ValueError('Invalid supported affinity')
    if np.isfinite(a[~good]).any():raise ValueError('Out-of-domain score was substituted')
    for k in ('ess','se'):
        if not np.isfinite(arrays[k][good]).all() or np.any(arrays[k][good]<0):raise ValueError('Invalid support')
    return receipt,arrays


def bounds(e,n):return [float(e.min()),float(n.min()),float(e.max()),float(n.max())]


def summary(a,idx):
    good=a['inside_domain'][idx]; v=a['affinity'][idx]; refs=a['reference_count'][idx][good]
    result=dict(captures=len(idx),supported=int(good.sum()),
        source_counts=np.bincount(a['source_code'][idx][good],minlength=8).tolist())
    for key,stem in [('affinity','affinity'),('ess','ess'),('se','se'),('geographic_rms','geographic_rms')]:
        x=a[key][idx]; finite=np.isfinite(x)
        result[stem+'_sum']=np.where(finite,x,0).sum(axis=0,dtype='f8').tolist()
        result[('score' if stem=='affinity' else stem)+'_counts']=finite.sum(axis=0).tolist()
        if stem=='affinity':
            result[stem+'_min']=np.min(v[good],axis=0).tolist() if good.any() else [[None]*3 for _ in range(7)]
            result[stem+'_max']=np.max(v[good],axis=0).tolist() if good.any() else [[None]*3 for _ in range(7)]
    result.update(reference_count_sum=refs.sum(axis=0,dtype='u8').tolist(),
        reference_count_counts=[int(good.sum())]*3,
        reference_count_min=refs.min(axis=0).tolist() if good.any() else [None]*3,
        reference_count_max=refs.max(axis=0).tolist() if good.any() else [None]*3)
    return result


def chunks(keys,maximum):
    order=np.argsort(keys,kind='stable');sortedkeys=keys[order]
    edges=np.r_[0,np.flatnonzero(np.diff(sortedkeys))+1,len(order)]
    for low,high in zip(edges[:-1],edges[1:]):
        for first in range(low,high,maximum):yield order[first:min(first+maximum,high)]


def manifold(target,stage,a):
    cells=pd.read_parquet(CELLS);m=json.loads((stage/'atlas/current_manifold/MANIFOLD.json').read_text())
    record=m['areas'];path=stage/record['url'].lstrip('/')
    if sha(path)!=record['sha256']:raise ValueError('Existing geometry checksum differs')
    raw=path.read_bytes();raw=gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw
    geometry=np.frombuffer(raw,dtype='<f4').reshape(m['rows'],12)
    if len(cells)!=m['rows'] or not np.allclose(geometry[:,:2],cells[['e','n']].to_numpy(),atol=.13,rtol=0):
        raise ValueError('Existing geometry order differs')
    key=np.floor(cells.e/500).astype('i8')*10000+np.floor(cells.n/500).astype('i8')
    key=key.to_numpy();order=np.argsort(key)
    capture_key=np.floor(a['e']/500).astype('i8')*10000+np.floor(a['n']/500).astype('i8')
    pos=np.searchsorted(key[order],capture_key)
    if np.any(pos>=len(key)) or not np.array_equal(key[order][pos],capture_key):raise ValueError('Unknown footprint')
    rows=order[pos];total=np.bincount(rows,minlength=len(cells))
    if not np.array_equal(total,cells.captures.to_numpy()) or not np.array_equal(total,geometry[:,2]):raise ValueError('3D population differs')
    good=a['inside_domain'];count=np.bincount(rows[good],minlength=len(cells))
    cols={'count':count.astype('<u4'),'total_count':total.astype('<u4')}
    for t in range(7):
        for r in range(3):
            value=np.full(len(cells),np.nan,dtype='<f4')
            np.divide(np.bincount(rows[good],weights=a['affinity'][good,t,r],minlength=len(cells)),count,out=value,where=count>0)
            cols[f'mean_affinity_{t}_{r}']=value
    rec=_binary(target,'manifold_summary.bin.gz',cols)
    rec.update(url=BASE+rec['file'],rows=len(cells),points=len(cells),areas_sha256=record['sha256'],cell_source_sha256=sha(CELLS),
        meaning='Equal-capture mean of individually scored affinities in the existing 3D display footprints; not a profile fitted to a grid cell.')
    for c in rec['layout'].values():c['shape']=[len(cells)]
    return rec


def overview(target,a):
    good=a['inside_domain'];e=a['e'][good];n=a['n'][good]
    key=np.floor(e/50).astype('i8')*100000+np.floor(n/50).astype('i8')
    keys,inverse,count=np.unique(key,return_inverse=True,return_counts=True)
    oe=(keys//100000)*50+25.;on=(keys%100000)*50+25.
    cols={'e':oe.astype('<f4'),'n':on.astype('<f4'),'count':count.astype('<u4')}
    for t in range(7):
        for r in range(3):cols[f'affinity_{t}_{r}']=(np.bincount(inverse,weights=a['affinity'][good,t,r])/count).astype('<f4')
    parts_by_setting={}
    (target/'overview').mkdir(exist_ok=True)
    for t in range(7):
        for r in range(3):
            parts=[]
            for i,first in enumerate(range(0,len(keys),500000)):
                idx=slice(first,min(first+500000,len(keys)))
                subset={k:cols[k][idx] for k in ('e','n','count',f'affinity_{t}_{r}')}
                rec=_binary(target,f'overview/{t}_{r}_{i:03d}.bin.gz',subset)
                rec.update(points=len(subset['e']),bounds=bounds(subset['e'],subset['n']));parts.append(rec)
            parts_by_setting[f'{t}_{r}']={'parts':parts}
    if int(count.sum())!=int(good.sum()):raise ValueError('Overview count does not conserve captures')
    return dict(by_setting=parts_by_setting,parts=parts_by_setting['4_1']['parts'],points=len(keys),captures=int(count.sum()),spacing_m=50,
        purpose='Capture-weighted display summary, used only when 50 metres is smaller than one screen pixel. Scientific capture scores remain unchanged.')



def package(stage,source=SOURCE):
    stage,source=Path(stage),Path(source);target=stage/'atlas/visual_recurrence';target.mkdir(parents=True,exist_ok=True)
    receipt,a=read_source(source);n=len(a['e']);parts=[]
    tile=np.floor(a['e']/20000).astype('i8')*10000+np.floor(a['n']/20000).astype('i8')
    (target/'parts').mkdir(exist_ok=True)
    for i,idx in enumerate(chunks(tile,32768)):
        # Both f8 arrays precede all four-byte columns, preserving typed-array alignment.
        columns={'capture_id':a['capture_id'][idx].astype('<f8'),'group_id':a['group_id'][idx].astype('<f8'),
            'e':a['e'][idx].astype('<f4'),'n':a['n'][idx].astype('<f4'),
            'source_code':a['source_code'][idx].astype('<i4'),'supported':a['inside_domain'][idx].astype('<u4')}
        for t in range(7):
            for r in range(3):
                for k in ('affinity','ess','se'):columns[f'{k}_{t}_{r}']=a[k][idx,t,r].astype('<f4')
        for r in range(3):columns[f'reference_count_{r}']=a['reference_count'][idx,r].astype('<u4')
        for t in range(7):columns[f'geographic_rms_{t}']=a['geographic_rms'][idx,t].astype('<f4')
        record=_binary(target,f'parts/{i:04d}.bin.gz',columns)
        record.update(points=len(idx),bounds=bounds(columns['e'],columns['n']),summary=summary(a,idx));parts.append(record)
        if i%25==0:print(time.strftime('%H:%M:%S'),'packaged',i,'parts',flush=True)
    record=dict(schema='visual-tolerance-capture-field-v1',metric_id=METRIC,model=MODEL,axes=2112,crs='EPSG:2056',complete=True,
        captures=n,supported=int(a['inside_domain'].sum()),curves=receipt['curves'],parts=parts,
        palette_stops_rgb=PALETTE,overview=overview(target,a),manifold_summary=manifold(target,stage,a),
        reference_captures=receipt['reference_captures'],score='Raw mean Gaussian visual affinity to eligible distant reference captures; not a percentile or percentage of identical landscapes.',
        reference_population='Equal weights within a reproducible reference sampled from the in-country original training cohort; acquisition-group exclusion when known. Uneven coverage and capture-source biases remain.',
        uncertainty='Reference sampling standard error and weight effective sample size are descriptive, not calibrated confidence intervals for landscape homogeneity.',
        provenance={'national_sha256':sha(source/'NATIONAL.json'),'identity_hash':receipt['identity_hash'],'packager_sha256':sha(__file__)},
        evidence_url=BASE+'evidence/',examples_url=BASE+'examples/')
    _json(target/'NATIONAL.json',_public_provenance(receipt))
    for name in ('PLAN.json','PANEL.json','RUNTIME.json','PREPARED.json'):
        _json(target/name,_public_provenance(json.loads((source/name).read_text())))
    _json(target/'RECURRENCE.json',record)
    return record

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',type=Path);p.add_argument('--source',type=Path,default=SOURCE)
    args=p.parse_args();r=package(args.stage,args.source);print(json.dumps({k:r[k] for k in ('captures','supported','metric_id')}))
