#!/usr/bin/env python
"""All-frame, all-atom means over observed valid regions; no semantic selection.

Each atomic shard is CSR-compatible and retains explicit observation flags.
Run --test, then --pilot through _gated_run.sh. Full production requires --all.
Existing source blob identities are stat-based, as recorded by the index; they
are not falsely upgraded to historical cryptographic identities. New products
are content-hashed. No large input blob is reread merely to hash it.
"""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[_name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time
import zipfile
import numpy as np
from numba import njit, set_num_threads
import index_landscape_signal as I

OUT=I.BASE/'landscape_content_separation_20260923/pooled_region_means'
CONTRACT={
 'version':1,'frames':I.N,'atoms':I.M,'regions_per_frame':64,
 'response':'Sum of positive stored region coefficients divided by count of valid regions, including region/atom zeros. No further normalization by feature norms.',
 'region_validity':'Frame decode valid AND region norm finite and strictly positive.',
 'missing':'Decode-invalid frame or zero valid regions: response_observed=false and empty sparse row. A valid all-zero frame is observed=true with an empty sparse row.',
 'precision':'Float64 summation; float32 stored mean; uint16 atom IDs; uint8 count of positive valid regions per atom. Optional maxima retain the original float16 coefficient precision.',
 'identity':'Every original code-shard frame retained in original local order; global_index checked against both native_shard and native_local. No top-k truncation, source, STL, season, geography or atom selection.',
 'csr':'Nonnegative finite coefficients required. Unsorted atom IDs accepted; duplicate atom IDs in one contributing region rejected. Output atom IDs sorted within each frame.',
 'resume':'Code, contract, source inventory, mask/mapping receipts, dictionary configuration and execution output options key each shard. A shard is complete only with a matching receipt and matching output hash.',
 'provenance_limit':'Source codes/norms retain their existing recorded resolved path/size/mtime identities. This does not establish an unrecorded historical decoder content hash.'}

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def ident(path,hashed=False):return I.ident(path,hashed)
def atomic_json(path,value):I.atomic_json(path,value)

def validate_identities(items):
    for path,old in items.items():
        assert ident(path,'sha256' in old)==old,f'Input identity drift: {path}'

def check_done(path,key):
    if not path.exists():return False
    old=json.loads(path.read_text());assert old['key']==key,f'Stale shard receipt: {path}'
    assert ident(old['output']['path'],True)==old['output'],f'Output identity drift: {path}'
    return True

@njit(cache=True)
def count_pairs(ip,ix,values,norms,decoded,m):
    n=len(decoded);ptr=np.zeros(n+1,np.int64);valid=np.zeros(n,np.uint8)
    frame_stamp=np.full(m,-1,np.int64);region_stamp=np.full(m,-1,np.int64)
    for f in range(n):
        count=0
        if decoded[f]:
            for r in range(64):
                rr=f*64+r
                if not np.isfinite(norms[rr]) or norms[rr]<=0:continue
                valid[f]+=1
                for q in range(ip[rr],ip[rr+1]):
                    a=int(ix[q]);v=values[q]
                    if region_stamp[a]==rr:raise ValueError('Duplicate atom within contributing region')
                    region_stamp[a]=rr
                    if v>0 and frame_stamp[a]!=f:frame_stamp[a]=f;count+=1
        ptr[f+1]=ptr[f]+count
    return ptr,valid

@njit(cache=True)
def fill_pairs(ip,ix,values,norms,decoded,ptr,valid,m,include_max):
    nnz=ptr[-1];atoms=np.empty(nnz,np.uint16);means=np.empty(nnz,np.float32)
    support=np.empty(nnz,np.uint8);maximum=np.empty(nnz if include_max else 0,np.float32)
    stamp=np.full(m,-1,np.int64);sums=np.empty(m,np.float64);counts=np.empty(m,np.uint8)
    mx=np.empty(m,np.float32);touched=np.empty(m,np.int32)
    for f in range(len(decoded)):
        if not decoded[f] or valid[f]==0:continue
        nt=0
        for r in range(64):
            rr=f*64+r
            if not np.isfinite(norms[rr]) or norms[rr]<=0:continue
            for q in range(ip[rr],ip[rr+1]):
                a=int(ix[q]);v=values[q]
                if v<=0:continue
                if stamp[a]!=f:
                    stamp[a]=f;sums[a]=np.float64(v);counts[a]=1;mx[a]=v;touched[nt]=a;nt+=1
                else:
                    sums[a]+=np.float64(v);counts[a]+=1
                    if v>mx[a]:mx[a]=v
        assert nt==ptr[f+1]-ptr[f]
        ordered=np.sort(touched[:nt])
        for j in range(nt):
            a=ordered[j];out=ptr[f]+j
            atoms[out]=a;means[out]=sums[a]/valid[f];support[out]=counts[a]
            if include_max:maximum[out]=mx[a]
    return atoms,means,support,maximum

def pool(ip,ix,values,norms,decoded,m,include_max=False):
    n=len(decoded)
    assert len(ip)==n*64+1 and ip[0]==0 and ip[-1]==len(ix)==len(values)
    assert np.all(np.diff(ip)>=0) and len(norms)==n*64
    assert np.issubdtype(ix.dtype,np.integer) and np.issubdtype(ip.dtype,np.integer)
    assert not len(ix) or (ix.min()>=0 and ix.max()<m)
    assert np.isfinite(values).all() and (values>=0).all()
    ptr,valid=count_pairs(ip,ix,values,norms,decoded,m)
    atoms,mean,support,maximum=fill_pairs(ip,ix,values,norms,decoded,ptr,valid,m,include_max)
    assert np.isfinite(mean).all() and (mean>0).all()
    arrays=dict(format=np.array(b'csr'),shape=np.array([n,m],np.int64),indptr=ptr,indices=atoms,data=mean,
                support_regions=support,decode_valid=decoded,valid_regions=valid,response_observed=decoded&(valid>0))
    if include_max:arrays['maximum']=maximum.astype(np.float16)
    return arrays

def write_npz(path,arrays,compression):
    tmp=path.with_suffix('.tmp.npz')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED if compression else zipfile.ZIP_STORED,
                         compresslevel=compression if compression else None,allowZip64=True) as z:
        for name,a in arrays.items():
            with z.open(name+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(a),allow_pickle=False)
    os.replace(tmp,path)

def battery():
    from scipy import sparse
    names=[]
    def yes(name,condition):assert condition,name;names.append(name)
    def refused(name,fn):
        failed=False
        try:fn()
        except (AssertionError,ValueError):failed=True
        yes(name,failed)
    rng=np.random.default_rng(20260923);n=7;m=71
    dense=np.where(rng.random((n,64,m))>.98,rng.integers(1,32,(n,64,m)),0).astype(np.float32)
    dense[0]=0;dense[0,63,70]=64;dense[1]=0;dense[1,:,2]=3
    dense[4]=0;dense[5]=0;dense[5,0,:]=1
    norms=np.ones((n,64),np.float32);norms[2,0]=0;norms[2,1]=np.nan;norms[2,2]=-1
    dense[2,0,4]=10000;norms[3]=0;decoded=np.ones(n,bool);decoded[6]=False
    def csr(d):
        x=sparse.csr_matrix(d.reshape(-1,d.shape[-1]));ip=x.indptr.astype(np.int64);ix=x.indices.copy();v=x.data.copy()
        for r in range(len(ip)-1):ix[ip[r]:ip[r+1]]=ix[ip[r]:ip[r+1]][::-1];v[ip[r]:ip[r+1]]=v[ip[r]:ip[r+1]][::-1]
        return ip,ix,v
    ip,ix,v=csr(dense);result=pool(ip,ix,v,norms.ravel(),decoded,m,True)
    actual=sparse.csr_matrix((result['data'],result['indices'],result['indptr']),shape=(n,m)).toarray()
    valid=np.isfinite(norms)&(norms>0)&decoded[:,None];den=valid.sum(1)
    reference=(dense*valid[:,:,None]).sum(axis=1,dtype=np.float64)/np.maximum(den,1)[:,None]
    yes('dense oracle with unsorted CSR and partially valid regions',np.allclose(actual,reference,rtol=1e-7,atol=0))
    yes('one firing divided by all64 valid regions; last region retained',actual[0,70]==1)
    yes('same firing in all64 regions retains its amplitude',actual[1,2]==3)
    yes('partially invalid norms excluded from numerator and denominator',result['valid_regions'][2]==61 and actual[2,4]<100)
    yes('zero norm frame and missing decode have explicit missing flags',not result['response_observed'][3] and not result['response_observed'][6] and result['indptr'][6]==result['indptr'][7])
    yes('valid allzero frame remains observed',result['response_observed'][4] and result['indptr'][4]==result['indptr'][5])
    yes('support counts include unique positive valid regions',result['support_regions'][result['indptr'][1]:result['indptr'][2]].tolist()==[64])
    parts=[]
    for lo,hi in [(0,2),(2,n)]:
        pp,ii,vv=csr(dense[lo:hi]);a=pool(pp,ii,vv,norms[lo:hi].ravel(),decoded[lo:hi],m)
        parts.append(sparse.csr_matrix((a['data'],a['indices'],a['indptr']),shape=(hi-lo,m)).toarray())
    yes('shard chunk boundary invariance',np.array_equal(np.vstack(parts),actual))
    big=np.zeros((1,64,32768),np.float32);big[0,0,32767]=64
    pp,ii,vv=csr(big);a=pool(pp,ii,vv,np.ones(64,np.float32),np.ones(1,bool),32768)
    yes('atom32767 and no frame top64 truncation',a['indices'].tolist()==[32767] and a['data'][0]==1 and result['indptr'][6]-result['indptr'][5]==71)
    dup_ip=np.r_[0,np.full(64,2)];refused('duplicate within contributing region rejected',lambda:pool(dup_ip,np.array([1,1]),np.array([1.,2.],np.float32),np.ones(64,np.float32),np.ones(1,bool),m))
    bad=v.copy();bad[0]=np.nan;refused('nonfinite coefficient rejected',lambda:pool(ip,ix,bad,norms.ravel(),decoded,m))
    bad=v.copy();bad[0]=-1;refused('negative coefficient rejected',lambda:pool(ip,ix,bad,norms.ravel(),decoded,m))
    refused('native global row order mismatch refused',lambda:I.check_rows(np.array([0,2]),np.array([1,0,1]),np.array([1,0,0]),1))
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);p=root/'part.npz';write_npz(p,result,1)
        loaded=sparse.load_npz(p);yes('output is standard scipy CSR readable',np.array_equal(loaded.toarray(),actual))
        done=root/'done.json';yes('interrupted output without receipt is incomplete',not check_done(done,'k'))
        atomic_json(done,dict(key='k',output=ident(p,True)));yes('matching receipt resumes',check_done(done,'k'))
        refused('stale code/input key refused',lambda:check_done(done,'different'))
        with p.open('ab') as f:f.write(b'corruption')
        refused('changed output refuses resume',lambda:check_done(done,'k'))
        tiny=root/'input';tiny.write_text('one');identity=ident(tiny,True);tiny.write_text('two')
        refused('input drift detected',lambda:validate_identities({str(tiny):identity}))
    return dict(status='PASS',checks=len(names),tests=names,code=ident(__file__,True))

def prepare(out,include_max,compression):
    out.mkdir(parents=True,exist_ok=True);(out/'parts').mkdir(exist_ok=True)
    inventory_path=I.OUT/'inventory.json';inventory=json.loads(inventory_path.read_text())
    assert len(inventory)==2028 and sum(s['frames'] for s in inventory)==I.N
    # Validate only required certified index products, not unrelated large scene data.
    existing=json.loads((I.OUT/'prepare.done.json').read_text())['products']
    required=[inventory_path,I.OUT/'native_shard.npy',I.OUT/'native_local.npy',I.OUT/'patch_decode_valid.npy']
    required_identity={str(p):existing[str(p)] for p in required};validate_identities(required_identity)
    paths=[Path(__file__),Path(I.__file__),I.OUT/'prepare.done.json',I.DICT/'score_meta.json',I.DICT/'summary.json',I.BASE/'global_atom_landscape_20260923/complete.json']
    inputs={str(p):ident(p,True) for p in paths};inputs.update(required_identity)
    inputs.update({str(I.DICT/n):ident(I.DICT/n) for n in ['params.pt','atoms.npy']})
    statistics=I.BASE/'global_atom_landscape_20260923/statistics.npz';inputs[str(statistics)]=ident(statistics)
    config=dict(contract=CONTRACT,inputs=inputs,include_max=include_max,compression=compression)
    key=digest(config);path=out/'prepare.done.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['key']==key,'Prepared generation drift: use a new output generation'
        assert ident(out/'contract.json',True)==old['contract_identity']
    else:
        atomic_json(out/'contract.json',config)
        atomic_json(path,dict(key=key,contract_identity=ident(out/'contract.json',True),prepared_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    return inventory,key

def process_shard(task):
    output,inv,key,include_max,compression=task;out=Path(output);start=time.perf_counter()
    validate_identities(inv['inputs']);shard_key=digest([key,inv]);done=out/'parts'/(inv['stem']+'.done.json')
    if check_done(done,shard_key):return dict(json.loads(done.read_text())['counts'],resumed=True)
    gi=np.load(I.CODES/(inv['stem']+'.global_index.npy'))
    I.check_rows(gi,np.load(I.OUT/'native_shard.npy',mmap_mode='r'),np.load(I.OUT/'native_local.npy',mmap_mode='r'),inv['shard'])
    decoded=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r')[gi]
    sidecar=next(p for p in inv['inputs'] if p.endswith('.rows.json'))
    assert np.array_equal(decoded,I.decode_mask(json.loads(Path(sidecar).read_text()),len(gi))), 'Decode mask/sidecar mismatch'
    load_start=time.perf_counter()
    with np.load(I.CODES/(inv['stem']+'.codes.npz')) as z:
        ip=z['indptr'];ix=z['indices'];raw=z['data'];shape=z['shape']
        assert raw.dtype==np.float16,'Unexpected source coefficient precision'
        v=raw.astype(np.float32);del raw
    norms=np.load(I.CODES/(inv['stem']+'.norms.npy')).astype(np.float32)
    assert np.array_equal(shape,[len(gi)*64,I.M])
    load_seconds=time.perf_counter()-load_start;pool_start=time.perf_counter()
    arrays=pool(ip,ix,v,norms,decoded,I.M,include_max);arrays['global_index']=gi
    pool_seconds=time.perf_counter()-pool_start
    # A deterministic bounded real-input oracle audits zeros and denominators,
    # independently of the compiled sparse pooling kernel.
    checks=min(8,len(gi));sample=np.unique(np.linspace(0,len(gi)-1,checks,dtype=int))
    for f in sample:
        reference=np.zeros(I.M,np.float64);support=np.zeros(I.M,np.uint8);den=0
        if decoded[f]:
            for rr in range(f*64,(f+1)*64):
                if not np.isfinite(norms[rr]) or norms[rr]<=0:continue
                den+=1;lo,hi=ip[rr:rr+2];active=v[lo:hi]>0
                np.add.at(reference,ix[lo:hi][active],v[lo:hi][active]);np.add.at(support,ix[lo:hi][active],1)
        lo,hi=arrays['indptr'][f:f+2];a=arrays['indices'][lo:hi]
        assert arrays['valid_regions'][f]==den and np.array_equal(a,np.flatnonzero(reference))
        assert np.allclose(arrays['data'][lo:hi],reference[a]/max(den,1),rtol=1e-7,atol=0)
        assert np.array_equal(arrays['support_regions'][lo:hi],support[a])
    source_bytes=sum(i['bytes'] for p,i in inv['inputs'].items() if p.endswith(('.codes.npz','.norms.npy')))
    nnz=len(arrays['data']);observed=arrays['response_observed'];nonempty=np.diff(arrays['indptr'])>0
    counts=dict(shard=inv['shard'],stem=inv['stem'],frames=len(gi),decoded_frames=int(decoded.sum()),
      observed_frames=int(observed.sum()),decode_missing_frames=int((~decoded).sum()),
      decoded_zero_valid_regions=int((decoded&~observed).sum()),partially_valid_frames=int(((arrays['valid_regions']>0)&(arrays['valid_regions']<64)).sum()),
      observed_zero_activation_frames=int((observed&~nonempty).sum()),positive_frame_atom_pairs=nnz,
      valid_regions=int(arrays['valid_regions'].sum()),positive_region_atom_pairs=int(arrays['support_regions'].sum()),
      real_oracle_frames=len(sample),source_bytes=source_bytes,uncompressed_array_bytes=sum(a.nbytes for a in arrays.values()),
      load_seconds=load_seconds,pool_seconds=pool_seconds)
    del ip,ix,v,norms
    write_start=time.perf_counter();product=out/'parts'/(inv['stem']+'.means.npz');write_npz(product,arrays,compression)
    counts.update(write_seconds=time.perf_counter()-write_start,output_bytes=product.stat().st_size)
    hash_start=time.perf_counter();output_identity=ident(product,True)
    counts['output_hash_seconds']=time.perf_counter()-hash_start
    # Reject source changes during reading before committing a receipt.
    validate_identities(inv['inputs'])
    counts.update(seconds=time.perf_counter()-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    atomic_json(done,dict(key=shard_key,input_identities=inv['inputs'],output=output_identity,counts=counts))
    return dict(counts,resumed=False)

def pilot_shards(inventory):
    groups={}
    for sh in inventory:groups.setdefault(sh['stem'].rsplit('-',1)[0],[]).append(sh)
    selected=[max(group,key=lambda s:(s['frames'],-s['shard'])) for group in groups.values()]
    expansion=groups['native_corrected__expansion-mapillary_expansion'];selected += [expansion[len(expansion)//2],inventory[0]]
    assert len({s['shard'] for s in selected})==10
    return sorted(selected,key=lambda s:s['shard'])

def run(args):
    start=time.perf_counter();set_num_threads(1);out=Path(args.output)
    cert=battery();inventory,key=prepare(out,args.include_max,args.compression)
    cert_path=out/'certificate.json'
    if not cert_path.exists():atomic_json(cert_path,cert)
    else:assert json.loads(cert_path.read_text())==cert,'Certificate drift'
    selected=pilot_shards(inventory) if args.pilot else inventory
    selection=dict(mode='pilot' if args.pilot else 'all',shards=[s['shard'] for s in selected],
      policy='Largest shard in each of eight source families, median expansion shard, and first tiny Google shard; deterministic metadata-only selection.' if args.pilot else 'All original shards, no selector.')
    selection_path=out/('pilot_selection.json' if args.pilot else 'all_selection.json')
    if selection_path.exists():assert json.loads(selection_path.read_text())==selection
    else:atomic_json(selection_path,selection)
    tasks=[(str(out),sh,key,args.include_max,args.compression) for sh in selected];counts=[]
    if args.workers==1:iterator=map(process_shard,tasks);executor=None
    else:
        executor=ProcessPoolExecutor(max_workers=args.workers);iterator=(f.result() for f in as_completed([executor.submit(process_shard,t) for t in tasks]))
    try:
        for result in iterator:
            counts.append(result);print(json.dumps(result),flush=True)
            atomic_json(out/'progress.json',dict(mode=selection['mode'],key=key,shards_this_invocation=len(counts),selected_shards=len(selected),
                total_shards=len(inventory),seconds=time.perf_counter()-start,frames=sum(c['frames'] for c in counts)))
    finally:
        if executor:executor.shutdown()
    expected_nnz=int(np.load(I.BASE/'global_atom_landscape_20260923/statistics.npz')['frame_count'].sum())
    observed_nnz=sum(c['positive_frame_atom_pairs'] for c in counts);source_bytes=sum(c['source_bytes'] for c in counts)
    all_source_bytes=sum(i['bytes'] for sh in inventory for p,i in sh['inputs'].items() if p.endswith(('.codes.npz','.norms.npy')))
    total_bytes=sum(c['output_bytes'] for c in counts);runtime=sum(c['seconds'] for c in counts)
    summary=dict(complete=not args.pilot,key=key,scope=selection,counts=counts,frames=sum(c['frames'] for c in counts),
      positive_frame_atom_pairs=observed_nnz,expected_full_frame_atom_pairs=expected_nnz,
      output_bytes=total_bytes,measured_shard_seconds=runtime,invocation_seconds=time.perf_counter()-start,
      extrapolated_single_worker_seconds_by_input_bytes=runtime*all_source_bytes/source_bytes,
      extrapolated_full_output_bytes_by_positive_pairs=total_bytes*expected_nnz/observed_nnz,
      warning='Pilot oversamples large shards/source diversity. ETA extrapolates observed throughput; source/disk caching and compression variation can change full-run timing. No full run was started.' if args.pilot else 'All frames/atoms retained; this response substrate provides no semantic interpretation.',
      certificate=ident(cert_path,True),selection=ident(selection_path,True))
    if not args.pilot:
        assert summary['frames']==I.N and observed_nnz==expected_nnz
        assert sum(c['decoded_frames'] for c in counts)==int(np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r').sum())
    atomic_json(out/('pilot_summary.json' if args.pilot else 'summary.json'),summary)
    atomic_json(out/('pilot_complete.json' if args.pilot else 'complete.json'),dict(key=key,complete=not args.pilot,
      receipts={str(out/'parts'/(sh['stem']+'.done.json')):ident(out/'parts'/(sh['stem']+'.done.json'),True) for sh in selected},
      summary=ident(out/('pilot_summary.json' if args.pilot else 'summary.json'),True)))
    print(json.dumps({k:v for k,v in summary.items() if k!='counts'},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--test',action='store_true');mode.add_argument('--pilot',action='store_true');mode.add_argument('--all',action='store_true')
    parser.add_argument('--output',default=str(OUT));parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--n-threads',type=int,choices=[1],default=1);parser.add_argument('--include-max',action='store_true')
    parser.add_argument('--compression',type=int,choices=range(10),default=1)
    args=parser.parse_args();assert args.workers>=1
    if args.test:print(json.dumps(battery(),indent=2))
    else:run(args)
