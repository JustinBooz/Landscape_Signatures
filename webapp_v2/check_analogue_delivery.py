"""Verify a completed analogue map package against sampled raw result rows.

All delivered point hashes/counts/IDs/curves and 3D means are checked; exact source
comparisons use the first and last supported IDs in each source shard. This checks
delivery, not perceptual interpretation or nearest-neighbour search quality.
"""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from visual_analogue_dispersion import RADII,SCORES,MEASURES,METRIC,MODEL,sha

def decode(folder,rec):
    p=folder/rec['file'];encoded=p.read_bytes()
    if len(encoded)!=rec['bytes'] or sha(p)!=rec['sha256']:raise ValueError('Delivery checksum differs: '+rec['file'])
    raw=gzip.decompress(encoded)
    import hashlib
    if len(raw)!=rec['raw_bytes'] or hashlib.sha256(raw).hexdigest()!=rec['raw_sha256']:raise ValueError('Decoded checksum differs')
    return {k:np.frombuffer(raw,dtype=v['dtype'],count=v['length'],offset=v['offset']) for k,v in rec['layout'].items()}

def check(stage,source):
    started=time.monotonic();stage,source=Path(stage),Path(source);folder=stage/'atlas/visual_analogue_dispersion';m=json.loads((folder/'DISPERSION.json').read_text());n=json.loads((source/'NATIONAL.json').read_text())
    assert m['complete'] and m['metric_id']==METRIC and m['model']==MODEL and m['captures']==n['captures']
    assert m['provenance']['source_receipt_sha256']==sha(source/'NATIONAL.json')
    sample={};source_ids=[];source_keys=[]
    fields=['capture_id','capture_e','capture_n','supported','closest_id','closest_distance',*MEASURES]
    for rec in n['files']:
        f=pd.read_parquet(source/rec['file'],columns=fields);good=f.loc[f.supported]
        source_ids.append(f.capture_id.to_numpy('i8'))
        source_keys.append(np.floor(f.capture_e.to_numpy()/500).astype('i8')*10000+np.floor(f.capture_n.to_numpy()/500).astype('i8'))
        if len(good):
            for row in good.iloc[[0,-1]].to_dict('records'):sample[int(row['capture_id'])]=row
    current=json.loads((stage/'atlas/current_manifold/MANIFOLD.json').read_text());ar=current['areas'];areas=np.frombuffer(gzip.decompress((stage/ar['url'].lstrip('/')).read_bytes()),dtype='<f4').reshape(ar['shape']);count=len(areas)
    keys=np.floor(areas[:,0]/500).astype('i8')*10000+np.floor(areas[:,1]/500).astype('i8');order=np.argsort(keys)
    original_ids=np.concatenate(source_ids);original_keys=np.concatenate(source_keys);source_order=np.argsort(original_ids);sorted_ids=original_ids[source_order];sorted_keys=original_keys[source_order]
    del source_ids,source_keys,original_ids,original_keys,source_order
    totals=np.zeros(count,dtype='i8');counts=totals.copy();sums={k:np.zeros(count) for k in MEASURES};ids=[];quantile_arrays={r:[] for r in RADII};seen=set();supported=0;max_error=0.
    for rec in m['parts']:
        d=decode(folder,rec);assert all(len(v)==rec['points'] for v in d.values());ids.append(d['capture_id'].astype('i8'))
        good=d['supported'].astype(bool);supported+=int(good.sum());curve=np.stack([d[k] for k in SCORES],axis=1)
        assert np.isfinite(curve[good]).all() and np.isnan(curve[~good]).all() and np.all(curve[good]>=0) and np.all(curve[good]<=1) and np.all(np.diff(curve[good],axis=1)<=1e-6)
        source_positions=np.searchsorted(sorted_ids,d['capture_id']);assert np.all(source_positions<len(sorted_ids)) and np.array_equal(sorted_ids[source_positions],d['capture_id'])
        # Display coordinates are float32 and may round across a 500 m edge.
        # The original float64 coordinates define the existing 3D footprint.
        point_keys=sorted_keys[source_positions];positions=np.searchsorted(keys[order],point_keys)
        assert np.all(positions<count) and np.array_equal(keys[order][positions],point_keys)
        ix=order[positions];totals+=np.bincount(ix,minlength=count);counts+=np.bincount(ix[good],minlength=count)
        for k in MEASURES:sums[k]+=np.bincount(ix[good],weights=d[k][good],minlength=count)
        for radius,k in zip(RADII,SCORES):quantile_arrays[radius].append(d[k][good])
        wanted=np.isin(d['capture_id'],list(sample))
        for i in np.flatnonzero(wanted):
            ident=int(d['capture_id'][i]);raw=sample[ident];seen.add(ident)
            assert d['e'][i]==np.float32(raw['capture_e']) and d['n'][i]==np.float32(raw['capture_n']) and d['closest_id'][i]==raw['closest_id']
            for k in (*MEASURES,'closest_distance'):
                expected=np.float32(raw[k]);assert d[k][i]==expected,(ident,k)
                max_error=max(max_error,float(abs(float(d[k][i])-raw[k])))
    allids=np.concatenate(ids);assert len(np.unique(allids))==len(allids)==m['captures'];assert seen==set(sample) and supported==m['supported']
    summary=decode(folder,m['manifold_summary']);assert np.array_equal(totals,summary['total_capture_count']) and np.array_equal(counts,summary['scored_capture_count'])
    max_mean_error=0.
    for k in MEASURES:
        means=np.divide(sums[k],counts,out=np.full(count,np.nan),where=counts>0);saved=summary['mean_'+k]
        assert np.array_equal(np.isnan(means),np.isnan(saved));assert np.allclose(means,saved,rtol=2e-7,atol=2e-7,equal_nan=True),k
        max_mean_error=max(max_mean_error,float(np.nanmax(abs(means-saved))))
    colour_error=0.
    for r in RADII:
        measured=np.quantile(np.concatenate(quantile_arrays[r]),[.02,.98]);saved=m['display']['colour_domains'][str(r)];err=float(np.max(abs(measured-saved)));assert err<1e-7;colour_error=max(colour_error,err)
    overview_count=0
    for rec in m['overview']['parts']:
        d=decode(folder,rec);overview_count+=int(d['count'].sum());assert np.isfinite(np.stack([d[k] for k in SCORES])).all()
    assert overview_count==supported
    photographs=m["photographic_examples"]
    for rec in photographs["files"]:
        path=folder/"examples"/rec["file"];assert path.stat().st_size==rec["bytes"] and sha(path)==rec["sha256"]
    assert photographs["binding_hashes"]["prepared"]==n["config"]["preparation_sha256"]
    return dict(complete=True,metric_id=METRIC,manifest_sha256=sha(folder/'DISPERSION.json'),captures=len(allids),supported=supported,
      photographic_examples=photographs["examples"],photographic_captures=photographs["captures"],point_parts=len(m['parts']),source_rows_checked=len(sample),original_score_float32_casts_exact=True,max_source_float32_error=max_error,
      max_manifold_mean_error=max_mean_error,max_colour_endpoint_float32_error=colour_error,
      checks=['all compressed and decoded hashes','all capture IDs unique and counts conserved','unsupported scores remain missing','bounded monotone curves','first/last supported capture per source shard reproduce exactly after float32 cast','3D capture totals and raw mean scores','support separate from index','full national contrast endpoints','overview capture conservation','exact public photographic payload hashes and reference binding'],seconds=time.monotonic()-started)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,default=Path(__file__).resolve().parents[1]/'v2_data/cloudflare_main_v2_20261008');p.add_argument('--source',type=Path,default=Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=check(a.stage,a.source);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
