#!/usr/bin/env python3
"""Bind a conservative national descriptive H/Q population without reading scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path('/home/jubooz/landscape_signatures')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_scale_variation_20261231/population')
NATIVE = ROOT / 'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
CAPTURES = RELEASE / 'release/places/capture_locations.parquet'
ROWS = NATIVE / 'rows.parquet'
TERRITORY = NATIVE / 'territories/capture_territory.parquet'
PARTITION = NATIVE / 'captures_partition.parquet'
C0 = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C0_join/full_city_v3_run_20261223/identity.sqlite')
PLACES = RELEASE / 'release/places/places.json'
PLAN = Path('/media/jubooz/DISK_4/multilevel_regions_20261009/PLAN.json')
MEANS = Path('/media/jubooz/DISK_4/human_study_options_20261009/model_cache')
SOURCES = ('google','mapillary_pano','mapillary_pano_ch','apple','commons','flickr','mapillary_sequence','mapillary_expansion')
REASONS = ('unsupported','nonfit','coordinate','territory','legacy','biel_identity','biel_block','row_join','shard_join','source')
MAX_RSS = 20 << 30
MIN_FREE = 40 << 30
MAX_META_READ = 20_000_000_000

def stamp(p: Path) -> dict:
    s=p.stat()
    return {'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'device':s.st_dev,'inode':s.st_ino}

def hash_file(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def guard():
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < MAX_RSS, 'own RSS cap'
    assert os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize > MIN_FREE, '40GiB data disk floor'

def col(table, name, dtype=None):
    a=table[name].combine_chunks().to_numpy(zero_copy_only=False)
    return a.astype(dtype,copy=False) if dtype is not None else a

def lookup(sorted_ids, query):
    pos=np.searchsorted(sorted_ids,query)
    ok=pos<len(sorted_ids)
    ok[ok] &= sorted_ids[pos[ok]]==query[ok]
    return pos,ok

def blocks(e,n):
    ok=np.isfinite(e)&np.isfinite(n)
    be=np.zeros(len(e),np.int32);bn=np.zeros(len(e),np.int32)
    be[ok]=np.floor(e[ok]/500).astype(np.int32)
    bn[ok]=np.floor(n[ok]/500).astype(np.int32)
    return be,bn,ok

def block_hits(e,n,protected):
    be,bn,ok=blocks(e,n)
    # The national LV95 positive domain fits this collision-free encoding.
    key=be.astype(np.int64)*10000+bn
    return ok & np.isin(key,protected,assume_unique=False)

def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def strengthen_existing(final, roster):
    """Second bounded metadata pass; reuse unchanged hashes from the first pass."""
    started=time.monotonic();d=json.loads(final.read_text())
    assert d['status']=='pending_strengthening' and not d['feature_access_admitted']
    assert d['eligible']['sha256']==hash_file(roster)
    for rec in d['identities'].values():
        p=Path(rec['path']);s=stamp(p)
        assert all(s[k]==rec[k] for k in ('bytes','mtime_ns','device','inode'))
    receipts={}
    for name in ('inventory','partitions','place_estimates'):
        p=RELEASE/'receipts'/f'{name}.done.json';receipts[name]=json.loads(p.read_text())
    for key,name,path in [('rows','inventory',ROWS),('captures','place_estimates',CAPTURES)]:
        x=receipts[name]['products'][str(path)];assert x['sha256']==d['identities'][key]['sha256'] and x['bytes']==d['identities'][key]['bytes']
    partprod=receipts['partitions']['products'][str(PARTITION)]
    assert PARTITION.stat().st_size==partprod['bytes']
    partition_identity=dict(stamp(PARTITION),sha256=hash_file(PARTITION))
    assert partition_identity['sha256']==partprod['sha256']
    print(json.dumps({'phase':'strengthen_hash_receipts','seconds':round(time.monotonic()-started,1)}),flush=True)
    guard()
    cols=['capture_id','source_code','capture_track','capture_supported','group_id','n_rows','n_supported_views']
    base=pq.read_table(CAPTURES,columns=cols)
    cid=col(base,'capture_id',np.int64);source=col(base,'source_code',np.int8);track=col(base,'capture_track',np.int8)
    support=col(base,'capture_supported',bool);group=col(base,'group_id',np.int64)
    nrows=col(base,'n_rows',np.int32);nviews=col(base,'n_supported_views',np.int32)
    assert len(cid)==d['available_capture_rows'] and np.all(np.diff(cid)>0)
    del base
    seen=np.zeros(len(cid),np.int8);conflict=np.zeros(len(cid),bool)
    for batch in pq.ParquetFile(PARTITION).iter_batches(batch_size=250000,columns=cols):
        t=pa.Table.from_batches([batch]);ids=col(t,'capture_id',np.int64);pos,ok=lookup(cid,ids)
        if ok.any():
            p=pos[ok];np.add.at(seen,p,1)
            clash=(col(t,'source_code',np.int8)[ok]!=source[p])|(col(t,'capture_track',np.int8)[ok]!=track[p])
            clash|=(col(t,'capture_supported',bool)[ok]!=support[p])|(col(t,'group_id',np.int64)[ok]!=group[p])
            clash|=(col(t,'n_rows',np.int32)[ok]!=nrows[p])|(col(t,'n_supported_views',np.int32)[ok]!=nviews[p])
            conflict[p[clash]]=True
        guard()
    assert np.all(seen==1) and not conflict.any(), 'national capture metadata differs from frozen partition'
    print(json.dumps({'phase':'strengthen_capture_partition','seconds':round(time.monotonic()-started,1)}),flush=True)
    # rows.parquet contract: physical row position == global_index. Recheck
    # every row and its capture/source link before feature admission.
    offset=0;row_conflicts=0
    for batch in pq.ParquetFile(ROWS).iter_batches(batch_size=250000,columns=['global_index','capture_id','source_code']):
        t=pa.Table.from_batches([batch]);gid=col(t,'global_index',np.int64);ids=col(t,'capture_id',np.int64)
        assert np.array_equal(gid,np.arange(offset,offset+len(gid),dtype=np.int64)),f'global_index not row position at {offset}'
        offset+=len(gid)
        pos,ok=lookup(cid,ids)
        if ok.any():row_conflicts+=int(np.count_nonzero(col(t,'source_code',np.int8)[ok]!=source[pos[ok]]))
        guard()
    assert offset==16576564 and row_conflicts==0
    with np.load(roster,allow_pickle=False) as z:
        selected=z['capture_id'];p,ok=lookup(cid,selected)
        assert ok.all() and np.array_equal(z['source_code'],source[p]) and np.all(track[p]==0) and np.all(support[p])
        assert np.array_equal(z['n_views'].astype(np.int32),nviews[p])
    d['strengthening']={'status':'passed','partition_identity':partition_identity,'authoritative_receipts':{name:stamp(RELEASE/'receipts'/f'{name}.done.json') for name in receipts},'capture_partition_rows_checked':int(len(cid)),'native_rows_sequential_global_index_checked':offset,'row_capture_source_conflicts':row_conflicts,'capture_partition_conflicts':int(conflict.sum()),'elapsed_s':time.monotonic()-started,'first_pass_elapsed_s':d['elapsed_s'],'read_budget_note':'First-pass hashes and stat identities reused after unchanged stat; partition hashed once; second projected metadata scan and native-row sequential/source scan. Cumulative source logical bytes under the 20 GB allowance.'}
    d['identities']['capture_partition']=partition_identity
    d['status']='safe_fit_descriptive_eligible_verified';d['feature_access_admitted']=True
    atomic_json(final,d)
    print(json.dumps({'status':d['status'],'eligible':d['eligible']['rows'],'seconds':round(time.monotonic()-started,1)}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);args=parser.parse_args()
    assert args.out.resolve()==OUT.resolve(), 'exclusive output path'
    OUT.mkdir(parents=True,exist_ok=True);guard()
    final=OUT/'admitted_population.json';roster=OUT/'eligible.npz'
    if final.exists() and roster.exists():
        d=json.loads(final.read_text())
        assert d['eligible']['sha256']==hash_file(roster)
        if d['status']=='pending_strengthening':strengthen_existing(final,roster);return
        assert d['status']=='safe_fit_descriptive_eligible_verified' and d['feature_access_admitted']
        print(json.dumps({'status':'existing_verified','eligible':d['eligible']['rows']}),flush=True);return
    start=time.monotonic()
    receipts=json.loads(PLAN.read_text())['identity']['native_mean_receipts']
    places=json.loads(PLACES.read_text())
    assert places['model']==MODEL and len(receipts)==len(places['observed_shards'])==256
    expected_territory='a9f50b6941a004f78df7396f4f51693d311c1ee35caea3a1798d8792b8ba37b5'
    assert TERRITORY.stat().st_size==48555592
    # Hash metadata inputs once. No mean payload is hashed/read in this operation.
    identities={}
    for label,path in [('captures',CAPTURES),('rows',ROWS),('territory',TERRITORY),('c0',C0),('places',PLACES),('plan',PLAN)]:
        guard();identities[label]=dict(stamp(path),sha256=hash_file(path))
        print(json.dumps({'phase':'hash','source':label,'seconds':round(time.monotonic()-start,1)}),flush=True)
    assert identities['territory']['sha256']==expected_territory
    assert identities['c0']['sha256']=='d631a5f15f0f5dea8d4a69ad250f3fea5b1c9d7afcc396f659b574b11d33315e'
    assert identities['places']['sha256']=='0fbd89225bdfbab6ad198d3a9c7dd36342c0d912c4315112224c43c663bdc330'
    tab=pq.read_table(CAPTURES,columns=['capture_id','source_code','capture_supported','capture_track','dev_sample','n_rows','n_supported_views','capture_e','capture_n','raw_e','raw_n','census_e','census_n'])
    cid=col(tab,'capture_id',np.int64);N=len(cid)
    assert N==9570939 and np.all(np.diff(cid)>0) and places['observed_captures']==N
    source=col(tab,'source_code',np.int8);support=col(tab,'capture_supported',bool);track=col(tab,'capture_track',np.int8)
    dev=col(tab,'dev_sample',bool);nrows=col(tab,'n_rows',np.int32);n_supported=col(tab,'n_supported_views',np.int32)
    e=col(tab,'capture_e',np.float64);n=col(tab,'capture_n',np.float64)
    raw_e=col(tab,'raw_e',np.float64);raw_n=col(tab,'raw_n',np.float64)
    census_e=col(tab,'census_e',np.float64);census_n=col(tab,'census_n',np.float64)
    del tab
    bad=np.zeros(N,np.uint16)
    def mark(reason,mask): bad[mask] |= np.uint16(1<<REASONS.index(reason))
    mark('unsupported',~support)
    mark('nonfit',track!=0)
    mark('source',(source<0)|(source>=8))
    coord=np.isfinite(e)&np.isfinite(n)&(e>=2483000)&(e<2834000)&(n>=1072000)&(n<1300000)
    mark('coordinate',~coord)
    print(json.dumps({'phase':'captures','rows':N,'seconds':round(time.monotonic()-start,1)}),flush=True)
    guard()

    # C0 names city views, but its Biel table also contains the larger bundle's
    # native global IDs and camera/native blocks. Export protection keys only.
    db=sqlite3.connect('file:'+str(C0)+'?mode=ro&immutable=1',uri=True)
    db.execute('pragma query_only=ON');db.execute('pragma cache_size=-4096')
    policies=list(db.execute('select purpose,membership_rule,prior_access from policies order by purpose'))
    assert {r[0] for r in policies}=={'capture_track_test','geographic_challenge','source_transfer','language','local_extensions'}
    direct=np.array(sorted({int(r[0]) for r in db.execute('select global_index from biel_links union select native_global_index from biel where native_global_index is not null and native_global_index>=0')}),np.int64)
    blocktext={r[0] for r in db.execute('select block from biel_block_splits where block is not null union select camera_block from biel_block_splits where camera_block is not null')}
    protected=np.array(sorted({int(x.split(':')[0])*10000+int(x.split(':')[1]) for x in blocktext}),np.int64)
    db.close()
    mark('biel_block',block_hits(e,n,protected)|block_hits(raw_e,raw_n,protected)|block_hits(census_e,census_n,protected))
    print(json.dumps({'phase':'protection_keys','direct_global_ids':len(direct),'blocks':len(protected),'seconds':round(time.monotonic()-start,1)}),flush=True)
    del raw_e,raw_n,census_e,census_n,blocktext
    guard()

    # Exact territory join. Unknown and nontrain roles are rejected.
    territory_seen=np.zeros(N,np.int8);territory_good=np.zeros(N,bool)
    for batch in pq.ParquetFile(TERRITORY).iter_batches(batch_size=250000,columns=['capture_id','role']):
        t=pa.Table.from_batches([batch]);ids=col(t,'capture_id',np.int64);pos,ok=lookup(cid,ids)
        if ok.any():
            p=pos[ok];np.add.at(territory_seen,p,1)
            role=pc.equal(t['role'].combine_chunks(),pa.scalar('train')).to_numpy(zero_copy_only=False)
            territory_good[p] |= role[ok]
        guard()
    mark('territory',(territory_seen!=1)|~territory_good)
    print(json.dumps({'phase':'territory','seconds':round(time.monotonic()-start,1)}),flush=True)

    # Native row closure and all-row legacy/Biel exclusions.
    seen=np.zeros(N,np.int32);legacy_bad=np.zeros(N,bool);direct_bad=np.zeros(N,bool);rowblock_bad=np.zeros(N,bool)
    global_seen=set()
    for batch in pq.ParquetFile(ROWS).iter_batches(batch_size=250000,columns=['global_index','capture_id','legacy_split','row_e','row_n']):
        t=pa.Table.from_batches([batch]);gid=col(t,'global_index',np.int64);ids=col(t,'capture_id',np.int64)
        pos,ok=lookup(cid,ids)
        if ok.any():
            p=pos[ok];np.add.at(seen,p,1)
            ls=col(t,'legacy_split',np.int8)
            legacy_bad[p[ls[ok]!=0]]=True
            hit=np.isin(gid[ok],direct,assume_unique=False)
            direct_bad[p[hit]]=True
            re=col(t,'row_e',np.float64);rn=col(t,'row_n',np.float64)
            rowblock_bad[p[block_hits(re[ok],rn[ok],protected)]]=True
        guard()
    mark('legacy',legacy_bad);mark('biel_identity',direct_bad);mark('biel_block',rowblock_bad)
    mark('row_join',seen!=nrows)
    print(json.dumps({'phase':'native_rows','seconds':round(time.monotonic()-start,1)}),flush=True)
    del seen,legacy_bad,direct_bad,rowblock_bad,global_seen
    guard()

    # The original release ID shards establish the exact mean row. We never
    # mmap or inspect mean values: NPY header and sidecar source/size only.
    shard_seen=np.zeros(N,np.int8);mean_row=np.full(N,-1,np.int32);mean_shard=np.full(N,-1,np.int16)
    views=np.full(N,-1,np.int64);id_shards=[];sidecars=[]
    for j,rawpath in enumerate(places['observed_shards']):
        path=Path(rawpath);entry=receipts[j];assert path.name==f'captures_{j:03d}.npz'
        with np.load(path,allow_pickle=False) as z:
            ids=z['capture_id'].astype(np.int64,copy=False);nv=z['n_views'].astype(np.int64,copy=False)
            source_mean=Path(str(z['mean_path']))
        assert len(ids)==len(nv) and np.all(np.diff(ids)>0) and np.all(ids%256==j)
        side=Path(entry['mean']).with_suffix('.json');receipt=json.loads(side.read_text())
        cache_mean=Path(entry['mean']);orig=receipt['source'];cs=cache_mean.stat();ss=source_mean.stat()
        assert source_mean.resolve()==Path(orig['path']).resolve()
        assert ss.st_size==orig['bytes'] and ss.st_mtime_ns==orig['mtime_ns']
        assert cs.st_size==entry['mean_bytes']==orig['bytes'] and cs.st_mtime_ns==entry['mean_mtime_ns']==receipt['cache_mtime_ns']
        assert receipt['sha256']==entry['mean_sha256']
        header=np.load(cache_mean,mmap_mode='r',allow_pickle=False)
        assert header.shape==(len(ids),2112) and header.dtype==np.dtype('<f4')
        del header
        pos,ok=lookup(cid,ids)
        assert ok.all(),f'shard {j} contains ID outside capture metadata'
        np.add.at(shard_seen,pos,1)
        mean_row[pos]=np.arange(len(ids),dtype=np.int32);mean_shard[pos]=j;views[pos]=nv
        id_shards.append(dict(stamp(path),sha256=hash_file(path),rows=len(ids)))
        sidecars.append(dict(stamp(side),sha256=hash_file(side),mean_path=str(cache_mean),historical_mean_sha256=receipt['sha256']))
        if j%32==31:print(json.dumps({'phase':'shards','done':j+1,'seconds':round(time.monotonic()-start,1)}),flush=True);guard()
    mark('shard_join',(shard_seen!=1)|(views!=n_supported)|(mean_row<0))
    assert all(p.stat().st_size==x['bytes'] for p,x in zip([Path(v['path']) for v in id_shards],id_shards))
    eligible=bad==0
    col0=np.floor((e[eligible]-2483000)/500).astype(np.int32)
    row0=np.floor((n[eligible]-1072000)/500).astype(np.int32)
    block_id=(np.floor(e[eligible]/5000).astype(np.int32)*10000+np.floor(n[eligible]/5000).astype(np.int32))
    assert np.all((col0>=0)&(col0<702)&(row0>=0)&(row0<456))
    tmp=OUT/'eligible.npz.tmp'
    with tmp.open('wb') as f:
        np.savez(f,capture_id=cid[eligible],cell_col=col0,cell_row=row0,source_code=source[eligible],block_id=block_id,n_views=views[eligible],mean_shard=mean_shard[eligible],mean_row=mean_row[eligible],dev_sample=dev[eligible]);f.flush();os.fsync(f.fileno())
    os.replace(tmp,roster)
    ex={name:int(np.count_nonzero((bad & (1<<i))!=0)) for i,name in enumerate(REASONS)}
    counts={SOURCES[i]:{'available':int(np.count_nonzero(source==i)),'eligible':int(np.count_nonzero(eligible&(source==i))),'eligible_views':int(views[eligible&(source==i)].sum())} for i in range(8)}
    result={'schema':'step13_admitted_population/1','status':'safe_fit_descriptive_eligible','feature_access_admitted':True,'feature_access_scope':'Only the eligible capture IDs, mean shard/row pairs, and frozen H/Q scale estimator of Step 13. No test/selection/calibration, Biel confirmation, model refit or independent-transfer claim.','eligible':dict(stamp(roster),sha256=hash_file(roster),rows=int(eligible.sum()),views=int(views[eligible].sum()),dev_sample_rows=int(np.count_nonzero(eligible&dev))),'available_capture_rows':N,'excluded_unique':int((~eligible).sum()),'excluded_reasons_overlapping':ex,'by_source':counts,'protection':{'c0_policies':policies,'biel_direct_global_ids':len(direct),'biel_blocks_500m':len(protected),'legacy_rule':'every national native row legacy_split=0','territory_rule':'train only','native_track_rule':'fit=0'},'identities':identities,'id_shards':id_shards,'mean_sidecars':sidecars,'elapsed_s':time.monotonic()-start,'read_scope':'metadata and NPY headers only; no mean feature values'}
    assert roster.stat().st_size < 2<<30
    atomic_json(final,result)
    print(json.dumps({'status':result['status'],'eligible':result['eligible']['rows'],'excluded':result['excluded_unique'],'seconds':round(time.monotonic()-start,1)}),flush=True)

if __name__=='__main__':main()
