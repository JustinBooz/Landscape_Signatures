#!/usr/bin/env python3
"""Stage native capture means for national/city regionalization, never upsample.

Each scope stores metadata-defined cell x source sums in the 2,112 unchanged
scene coordinates. A durable postimage journal makes every shard redo-safe.
Heavy execution must enter through _gated_run.sh; CLI --plan only builds metadata.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '16')
os.environ.setdefault('OMP_NUM_THREADS', '16')
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path('/home/jubooz/landscape_signatures')
OUT = Path('/media/jubooz/DISK_4/multilevel_regions_20261009')
CACHE = Path('/media/jubooz/DISK_4/multilevel_map_input_cache_20261009/READY.json')
MEANS = Path('/media/jubooz/DISK_4/human_study_options_20261009/model_cache')
CATALOG = ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive/major_city_catalog.json'
MANIFEST = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/places/places.json')
SOURCES = ['google', 'mapillary_pano', 'mapillary_pano_ch', 'apple', 'commons', 'flickr', 'mapillary_sequence', 'mapillary_expansion']
SCHEMA = 'native-scene-cell-source-globalblock-v1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024), b''):h.update(b)
    return h.hexdigest()

def dirsync(path):
    fd=os.open(path, os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def savej(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path);dirsync(path.parent)

def savez(path, **arrays):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays);f.flush();os.fsync(f.fileno())
    tmp.replace(path);dirsync(path.parent)

def log(event, **kwargs):
    print(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'),event=event,**kwargs)),flush=True)

def inputs():
    cache=json.loads(CACHE.read_text())
    def cached(path):
        entry=cache['files'][str(path)];p=Path(entry['destination']);st=p.stat()
        assert st.st_size==entry['bytes'] and st.st_mtime_ns==entry['destination_mtime_ns'],str(p)
        return p
    assert sha(MANIFEST)==cache['manifest_sha256']
    manifest=json.loads(cached(MANIFEST).read_text())
    assert manifest['model']==cache['model'] and manifest['axes']==2112
    meta=pd.read_parquet(cached(manifest['metadata']),columns=['capture_id','capture_e','capture_n','source_code','capture_supported'])
    meta=meta.sort_values('capture_id').reset_index(drop=True)
    assert meta.capture_id.is_unique
    receipts=[]
    for p in manifest['observed_shards']:
        dest=cached(p)
        with np.load(dest) as z:source=Path(str(z['mean_path']))
        mean=MEANS/source.name;r=json.loads(mean.with_suffix('.json').read_text())
        orig=r['source'];ss=source.stat();ms=mean.stat()
        assert source.resolve()==Path(orig['path']).resolve()
        assert ss.st_size==orig['bytes'] and ss.st_mtime_ns==orig['mtime_ns'],str(source)
        assert ms.st_size==orig['bytes'] and ms.st_mtime_ns==r['cache_mtime_ns'],str(mean)
        receipts.append(dict(shard=str(dest),mean=str(mean),mean_sha256=r['sha256'],mean_bytes=ms.st_size,mean_mtime_ns=ms.st_mtime_ns))
    identity=dict(schema=SCHEMA,model=manifest['model'],axis_count=2112,
                  places_manifest_sha256=cache['manifest_sha256'],cache_receipt_sha256=sha(CACHE),
                  catalog_sha256=sha(CATALOG),source_schema_sha256=sha(ROOT/'graph_pipeline/explanatory_axes/multilevel/schema.py'),
                  capture_count=int(manifest['observed_captures']),source_names=SOURCES,
                  weighting='Each supported recorded capture contributes once within each geographic scope; axes unchanged and unweighted.',
                  accumulation_dtype='float64',native_mean_receipts=receipts)
    return identity,meta

def specs():
    national=dict(slug='national',fit_slug='national',name='Switzerland',H=456,W=702,x0=2483000.,y0=1072000.,cell_m=500,block_m=5000,core_width_m=None)
    cities=json.loads(CATALOG.read_text())['cities']
    result=[national]
    for c in cities:
        result.append(dict(slug=c['slug'],fit_slug=c['fit_slug'],name=c['name'],H=580,W=580,
                           x0=c['center_e_km']*1000-14500,y0=c['center_n_km']*1000-14500,
                           cell_m=50,block_m=500,core_width_m=15000,core_buffer_m=7000,
                           center_e=c['center_e_km']*1000,center_n=c['center_n_km']*1000))
    assert len(result)==56 and len({s['slug'] for s in result})==56
    return result

def selected(meta,s):
    e=meta.capture_e.to_numpy();n=meta.capture_n.to_numpy()
    return (meta.capture_supported.to_numpy()&np.isfinite(e)&np.isfinite(n)&
            (e>=s['x0'])&(e<s['x0']+s['W']*s['cell_m'])&(n>=s['y0'])&(n<s['y0']+s['H']*s['cell_m']))

def plan(identity,meta):
    complete=OUT/'PLAN.json'
    if complete.exists():
        p=json.loads(complete.read_text());assert p['identity']==identity;return p
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'scopes').mkdir(exist_ok=True);(OUT/'shard_plans').mkdir(exist_ok=True)
    capture_ids=[];group_ids=[];offset=0;scopes=[];audit=[]
    ids=meta.capture_id.to_numpy();src=meta.source_code.to_numpy()
    assert set(np.unique(src))<=set(range(len(SOURCES)))
    for s in specs():
        ok=selected(meta,s);ix=np.flatnonzero(ok)
        col=np.floor((meta.capture_e.to_numpy()[ix]-s['x0'])/s['cell_m']).astype(np.int64)
        row=np.floor((meta.capture_n.to_numpy()[ix]-s['y0'])/s['cell_m']).astype(np.int64)
        cell=row*s['W']+col
        be=np.floor(meta.capture_e.to_numpy()[ix]/s['block_m']).astype(np.int64)
        bn=np.floor(meta.capture_n.to_numpy()[ix]/s['block_m']).astype(np.int64)
        assert ((be>=0)&(be<10000)&(bn>=0)&(bn<10000)).all()
        raw_blocks=be*10000+bn
        # Preserve globally anchored resampling blocks. A cell crossing a block
        # boundary is split into separate groups with duplicate cell/source IDs.
        keys=(cell*len(SOURCES)+src[ix])*100000000+raw_blocks
        unique,inverse,count=np.unique(keys,return_inverse=True,return_counts=True)
        cells=(unique//100000000)//len(SOURCES);sources=(unique//100000000)%len(SOURCES)
        block_ids=unique%100000000
        assert np.array_equal(block_ids[inverse],raw_blocks)
        path=OUT/'scopes'/s['slug'];path.mkdir(exist_ok=True)
        savez(path/'groups.npz',cell_ids=cells.astype(np.int32),source_codes=sources.astype(np.int8),
              count=count.astype(np.int64),block_ids=block_ids.astype(np.int32),source_names=np.array(SOURCES))
        geometry=dict(s,crs='EPSG:2056',axis_count=2112,model=identity['model'],groups=len(unique),
                      capture_count=int(count.sum()),global_group_offset=offset,
                      spatial_id='row-major south-up: row*W+column; rows increase northwards',
                      bounds=[s['x0'],s['y0'],s['x0']+s['W']*s['cell_m'],s['y0']+s['H']*s['cell_m']],
                      block_origin=[0,0],block_id_encoding='floor(e/block_m)*10000 + floor(n/block_m)',
                      group_key='cell_id x source_code x global block_id; cell/source duplicates are intentional when a cell crosses a global block boundary',
                      block_rule='Global LV95 blocks, matching the prior instrument. Cell/source groups crossing a block boundary are split.',
                      source_names=SOURCES,input_identity_file='../../PLAN.json',
                      excluded_from_scope=int(len(meta)-len(ix)),native_coordinates=True)
        savej(path/'geometry.json',geometry);scopes.append(geometry)
        capture_ids.append(ids[ix]);group_ids.append((inverse+offset).astype(np.int32))
        for j in np.unique([0,len(unique)//2,len(unique)-1,int(count.argmax())]):
            audit.append(dict(scope=s['slug'],group=int(j),global_group=int(offset+j),cell=int(cells[j]),source=int(sources[j]),block_id=int(block_ids[j]),expected_count=int(count[j])))
        offset+=len(unique)
        log('metadata_scope',scope=s['slug'],groups=len(unique),captures=len(ix))
    required=offset*2112*8
    free=shutil.disk_usage(OUT).free
    assert free>required+20*1024**3,(free,required)
    ci=np.concatenate(capture_ids);gi=np.concatenate(group_ids);del capture_ids,group_ids
    # Native release shards use capture_id modulo 256, independently checked at read time.
    buckets=ci%len(identity['native_mean_receipts']);order=np.argsort(buckets,kind='stable')
    lengths=np.bincount(buckets,minlength=len(identity['native_mean_receipts']));cuts=np.r_[0,np.cumsum(lengths)]
    for j in range(len(lengths)):
        q=order[cuts[j]:cuts[j+1]]
        savez(OUT/'shard_plans'/f'{j:03d}.npz',capture_ids=ci[q],global_groups=gi[q])
    p=dict(identity=identity,scopes=scopes,groups=offset,memberships=int(len(ci)),sums_bytes=required,
           excluded_unsupported_or_nonfinite=int((~(meta.capture_supported & np.isfinite(meta.capture_e)&np.isfinite(meta.capture_n))).sum()),
           independent_checks=audit,created_unix=time.time())
    savej(complete,p);log('plan_ready',groups=offset,memberships=len(ci),sums_gib=required/1024**3)
    return p

def allocate(p):
    done=OUT/'ALLOCATED.json'
    if done.exists():return
    assert not (OUT/'progress.json').exists()
    for s in p['scopes']:
        fn=OUT/'scopes'/s['slug']/'sums.npy'
        a=np.lib.format.open_memmap(fn,mode='w+',dtype=np.float64,shape=(s['groups'],2112))
        # A newly truncated NPY file is zero-filled by the filesystem; keep it
        # sparse instead of needlessly writing 55 GiB of zeros before scoring.
        assert np.array_equal(a[0],np.zeros(2112)) and np.array_equal(a[-1],np.zeros(2112))
        a.flush();del a
        with fn.open('rb') as f:os.fsync(f.fileno())
    savej(done,dict(groups=p['groups'],dtype='float64',shape_tail=2112))
    log('allocated',scopes=len(p['scopes']),logical_gib=p['sums_bytes']/1024**3)

def apply_journal(p,maps):
    path=OUT/'shard_redo.npz'
    with np.load(path) as z:
        groups=z['groups'];values=z['values'];next_shard=int(z['next_shard'])
        for s,a in zip(p['scopes'],maps):
            lo=s['global_group_offset'];hi=lo+s['groups'];start=np.searchsorted(groups,lo);end=np.searchsorted(groups,hi)
            if end>start:
                a[groups[start:end]-lo]=values[start:end];a.flush()
                with (OUT/'scopes'/s['slug']/'sums.npy').open('rb') as f:os.fsync(f.fileno())
        savez(OUT/'audit_progress.npz',sums=z['audit_sums'],count=z['audit_counts'],seen=z['seen'],group_counts=z['group_counts'])
        savej(OUT/'progress.json',dict(next_shard=next_shard,observed_captures=int(z['seen']),updated_unix=time.time()))
    path.unlink();dirsync(OUT)
    log('shard_committed',shard=next_shard,of=len(p['identity']['native_mean_receipts']))

def run(p,meta):
    if (OUT/'READY.json').exists():return
    allocate(p)
    maps=[np.load(OUT/'scopes'/s['slug']/'sums.npy',mmap_mode='r+') for s in p['scopes']]
    if (OUT/'shard_redo.npz').exists():apply_journal(p,maps)
    start=json.loads((OUT/'progress.json').read_text())['next_shard'] if (OUT/'progress.json').exists() else 0
    na=len(p['independent_checks']);audit_sums=np.zeros((na,2112),np.float64);audit_counts=np.zeros(na,np.int64);seen=0
    group_counts=np.zeros(p['groups'],np.int64)
    if (OUT/'audit_progress.npz').exists():
        z=np.load(OUT/'audit_progress.npz');audit_sums=z['sums'];audit_counts=z['count'];seen=int(z['seen']);group_counts=z['group_counts']
    ids_all=meta.capture_id.to_numpy();scope_lookup={s['slug']:s for s in p['scopes']}
    audit_by_scope={}
    for j,a in enumerate(p['independent_checks']):audit_by_scope.setdefault(a['scope'],[]).append((j,a))
    for j in range(start,len(p['identity']['native_mean_receipts'])):
        t=time.time();entry=p['identity']['native_mean_receipts'][j]
        with np.load(entry['shard']) as z:ids=z['capture_id']
        assert (np.diff(ids)>0).all() and (ids%256==j).all()
        pos=np.searchsorted(ids_all,ids);assert np.array_equal(ids_all[pos],ids)
        x=np.load(entry['mean'],mmap_mode='r')
        assert x.shape==(len(ids),2112) and x.dtype==np.float32 and np.isfinite(x).all()
        # Validate complete cached content against its reconstruction/copy receipt while resident.
        assert sha(entry['mean'])==entry['mean_sha256']
        with np.load(OUT/'shard_plans'/f'{j:03d}.npz') as z:
            memberships=z['capture_ids'];target=z['global_groups']
        col=np.searchsorted(ids,memberships);assert np.array_equal(ids[col],memberships)
        groups,inverse=np.unique(target,return_inverse=True)
        mat=csr_matrix((np.ones(len(col),np.float64),(inverse,col)),shape=(len(groups),len(ids)))
        group_counts[groups]+=np.bincount(inverse,minlength=len(groups))
        values=mat@x
        for s,a in zip(p['scopes'],maps):
            lo=s['global_group_offset'];hi=lo+s['groups'];begin=np.searchsorted(groups,lo);end=np.searchsorted(groups,hi)
            if end>begin:values[begin:end]+=a[groups[begin:end]-lo]
        # Independent checks reclassify raw capture coordinates, not staging group indices.
        e=meta.capture_e.to_numpy()[pos];n=meta.capture_n.to_numpy()[pos];sources=meta.source_code.to_numpy()[pos]
        for slug,checks in audit_by_scope.items():
            s=scope_lookup[slug]
            valid=(e>=s['x0'])&(e<s['x0']+s['W']*s['cell_m'])&(n>=s['y0'])&(n<s['y0']+s['H']*s['cell_m'])
            raw_cell=np.floor((n-s['y0'])/s['cell_m']).astype(np.int64)*s['W']+np.floor((e-s['x0'])/s['cell_m']).astype(np.int64)
            raw_block=np.floor(e/s['block_m']).astype(np.int64)*10000+np.floor(n/s['block_m']).astype(np.int64)
            for ai,check in checks:
                take=np.flatnonzero(valid&(raw_cell==check['cell'])&(sources==check['source'])&(raw_block==check['block_id']))
                if len(take):audit_sums[ai]+=np.sum(x[take],axis=0,dtype=np.float64);audit_counts[ai]+=len(take)
        seen+=len(ids)
        savez(OUT/'shard_redo.npz',groups=groups,values=values,next_shard=np.int64(j+1),
              audit_sums=audit_sums,audit_counts=audit_counts,seen=np.int64(seen),group_counts=group_counts)
        del values,x,mat
        apply_journal(p,maps)
        log('shard_timing',shard=j+1,seconds=round(time.time()-t,3),groups=len(groups),memberships=len(col))
    assert seen==p['identity']['capture_count']==len(meta)
    verify(p,maps,audit_sums,audit_counts,seen,group_counts)

def verify(p,maps,audit_sums,audit_counts,seen,group_counts):
    checks=[];lookup={s['slug']:(s,a) for s,a in zip(p['scopes'],maps)}
    for i,record in enumerate(p['independent_checks']):
        s,a=lookup[record['scope']];count=record['expected_count']
        assert count==audit_counts[i]
        actual=np.array(a[record['group']]);expected=audit_sums[i]
        assert np.allclose(actual,expected,rtol=1e-12,atol=1e-10)
        checks.append(dict(record,mean_max_abs_error=float(np.max(np.abs(actual-expected))/count)))
    files=[]
    for s,a in zip(p['scopes'],maps):
        base=OUT/'scopes'/s['slug'];z=np.load(base/'groups.npz');count=z['count']
        assert len(count)==s['groups'] and int(count.sum())==s['capture_count'] and (count>0).all()
        offset=s['global_group_offset'];assert np.array_equal(group_counts[offset:offset+len(count)],count)
        for start in range(0,len(a),2048):assert np.isfinite(a[start:start+2048]).all()
        for name in ['geometry.json','groups.npz','sums.npy']:
            path=base/name;files.append(dict(path=str(path.relative_to(OUT)),bytes=path.stat().st_size,sha256=sha(path)))
        log('scope_verified',scope=s['slug'],groups=s['groups'],captures=s['capture_count'])
    ready=dict(schema=SCHEMA,model=p['identity']['model'],axis_count=2112,native_capture_count=seen,
               scope_count=len(p['scopes']),group_count=p['groups'],memberships=p['memberships'],
               means_rule='sums.npy / groups.npz[count][:,None]; float64 accumulation from native float32 capture means',
               source_names=SOURCES,scopes=[dict(slug=s['slug'],directory='scopes/'+s['slug'],geometry='scopes/'+s['slug']+'/geometry.json') for s in p['scopes']],
               input_identity=p['identity'],independent_raw_coordinate_checks=checks,files=files,
               plan_sha256=sha(OUT/'PLAN.json'),script_sha256=sha(__file__),completed_unix=time.time())
    savej(OUT/'READY.json',ready);log('ready',scopes=len(p['scopes']),groups=p['groups'],captures=seen)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',action='store_true');args=ap.parse_args()
    identity,meta=inputs();p=plan(identity,meta)
    if not args.plan:run(p,meta)

if __name__=='__main__':main()
