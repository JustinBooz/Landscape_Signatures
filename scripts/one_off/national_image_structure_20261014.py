#!/usr/bin/env python3
"""Whole supported-image discovery from the frozen national score release.

One original-shard read, resumable verified tiles, exact float16 histograms and
feature-pair bit counts. Never creates image-by-image distances or fits a model.
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(_v,'4')
import argparse,ctypes,hashlib,io,json,resource,shutil,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtri
from threadpoolctl import threadpool_limits
from national_pattern_engine import file_sha,write_json

ROOT=Path(__file__).resolve().parents[2]
RELEASE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
OUT=Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
REG=ROOT/'v2/national_image_structure_registration_20261014.md'
CPP=Path(__file__).with_name('national_image_structure_kernel.cpp')
MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
D=2112; M=2*D; SHARDS_PER_TILE=128; THREADS=4; TAILS=(.05,.1,.2)
FAMILIES=['google','mapillary','mapillary','apple','commons','flickr','mapillary','mapillary']

def read(p):return json.loads(Path(p).read_text())
def log(*s):print(time.strftime('%Y-%m-%d %H:%M:%S'),*s,flush=True)
def save_array(p,x):
    p=Path(p);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:np.save(f,x,allow_pickle=False);f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def free_guard():
    if shutil.disk_usage(OUT).free<100*1024**3:raise RuntimeError('EXTERNAL_2 reserve below100GiB')
def artifact(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=file_sha(p))
def read_score_entry(entry):
    src=Path(entry['path']);st=src.stat();assert st.st_size==entry['bytes'] and st.st_mtime_ns==entry['mtime_ns']
    data=src.read_bytes();assert len(data)==entry['bytes'];view=memoryview(data)
    h=hashlib.sha256()
    for off in np.linspace(0,max(0,len(data)-(1<<20)),64).astype(np.int64):h.update(view[int(off):int(off)+(1<<20)])
    assert h.hexdigest()==entry['sampled_sha256'], 'Release sampled identity mismatch: '+str(src)
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        result={key:z[key] for key in ('scores','global_index','capture_id','support_bits','observed_cells')}
    result['identity']=dict(path=str(src),sha256=hashlib.sha256(data).hexdigest(),sampled_sha256=h.hexdigest(),sampled_matches_release=True,bytes=len(data))
    return result
def lib(out):
    path=out/'kernel.so';b=dict(source=file_sha(CPP),flags=['-O3','-march=native','-shared','-fPIC','-fopenmp'])
    if (out/'KERNEL.json').exists():
        old=read(out/'KERNEL.json');assert old['binding']==b and old['binary_sha256']==file_sha(path)
    else:
        subprocess.run(['g++',*b['flags'],str(CPP),'-o',str(path)],check=True)
        write_json(out/'KERNEL.json',dict(binding=b,binary_sha256=file_sha(path)))
    dll=ctypes.CDLL(str(path)); ptr=ctypes.c_void_p;integer=ctypes.c_int
    dll.histogram.argtypes=[ptr,ptr,ptr,integer,integer,integer,integer]
    dll.intersections.argtypes=[ptr,ptr,integer,integer,integer]
    dll.moments.argtypes=[ptr,ptr,ptr,ptr,integer,integer,integer,integer,integer]
    return dll
def hist_call(dll,x,s,h):
    assert x.dtype==np.float16 and x.flags.c_contiguous and s.dtype==np.uint8 and s.flags.c_contiguous
    assert h.dtype==np.uint32 and h.flags.c_contiguous and len(s)==len(x) and int(s.max())<len(h)
    dll.histogram(x.ctypes.data,s.ctypes.data,h.ctypes.data,len(x),x.shape[1],len(h),THREADS)
def packed(mask):
    pad=(-mask.shape[1])%64
    return np.ascontiguousarray(np.packbits(np.pad(mask,((0,0),(0,pad))),axis=1,bitorder='little')).view(np.uint64)
def intersect(dll,bits):
    assert bits.dtype==np.uint64 and bits.flags.c_contiguous
    y=np.empty((len(bits),len(bits)),np.uint32)
    dll.intersections(bits.ctypes.data,y.ctypes.data,len(bits),bits.shape[1],THREADS);return y
def ordered_values():
    k=np.arange(65536,dtype=np.uint16);b=np.where(k<32768,~k,k^np.uint16(0x8000)).astype(np.uint16)
    return b.view(np.float16).astype(np.float64)
VALUES=ordered_values()
def quantiles_from_hist(hist,qs):
    h=np.asarray(hist,np.uint64);n=int(h.sum());assert n>0
    c=np.cumsum(h);answers=[]
    for q in qs:
        pos=(n-1)*q;lo=int(np.floor(pos));hi=int(np.ceil(pos))
        a=VALUES[np.searchsorted(c,lo+1)];b=VALUES[np.searchsorted(c,hi+1)]
        answers.append(a+(b-a)*(pos-lo))
    return np.array(answers)
def normal_from_hist(h):
    h=np.asarray(h,np.float64);n=h.sum();z=np.zeros(65536,np.float32)
    if np.count_nonzero(h)<2:return z
    use=h>0;r=np.cumsum(h)[use]-.5*h[use]+.5
    v=ndtri((r-.5)/n);mu=np.sum(v*h[use])/n;sd=np.sqrt(np.sum((v-mu)**2*h[use])/n)
    z[use]=((v-mu)/sd).astype(np.float32);return z

def certify(out,dll):
    from scipy.stats import rankdata
    rng=np.random.default_rng(20261014);x=rng.normal(size=(317,11)).astype(np.float16)
    x[:12,0]=0;x[12:25,1]=1;x[:4,2]=[-2,-1,1,2];s=rng.integers(0,3,len(x),dtype=np.uint8)
    h=np.zeros((3,11,65536),np.uint32);hist_call(dll,x,s,h)
    keys=x.view(np.uint16);keys=np.where(keys&32768,~keys,keys^32768).astype(np.uint16)
    for k in range(3):
        for a in range(11):
            assert np.array_equal(h[k,a],np.bincount(keys[s==k,a],minlength=65536))
            v=x[s==k,a].astype(float);r=ndtri((rankdata(v)-.5)/len(v));r=(r-r.mean())/r.std()
            assert np.allclose(normal_from_hist(h[k,a])[keys[s==k,a]],r,atol=2e-7)
    qs=[.05,.1,.2,.8,.9,.95]
    for a in range(11):assert np.allclose(quantiles_from_hist(h[:,a].sum(axis=0),qs),np.quantile(x[:,a].astype(float),qs),atol=1e-12)
    masks=(x.T>.1);assert np.array_equal(intersect(dll,packed(masks)),masks.astype(np.uint32)@masks.astype(np.uint32).T)
    # Includes a short last word and ties; signed zero is canonicalized on ingest.
    write_json(out/'CERTIFICATION.json',dict(complete=True,histogram_exact=True,linear_quantiles_exact=True,normal_midranks=True,bit_counts_exact=True,rows=317,axes=11,strata=3,source=file_sha(__file__),kernel=file_sha(CPP)))

def metadata(out):
    target=out/'metadata.parquet';receipt=out/'METADATA.json'
    if receipt.exists():
        r=read(receipt);assert r['source_sha256']==file_sha(RELEASE/'views.parquet')
        assert r['artifact']['sha256']==file_sha(target);return pd.read_parquet(target),r
    cols=['global_index','capture_id','group_id','n_usable','usable_bits','n_views_capture','capture_e','capture_n','source_code']
    m=pq.read_table(RELEASE/'views.parquet',columns=cols,use_threads=False).to_pandas().sort_values('global_index').reset_index(drop=True)
    assert len(m)==16031413 and not m.global_index.duplicated().any() and m.n_usable.between(1,64).all()
    assert m.source_code.between(0,7).all()
    names=sorted(set(FAMILIES));family=np.array([names.index(FAMILIES[i]) for i in range(8)],np.uint8)[m.source_code.to_numpy()]
    edges=np.quantile(m.n_usable.to_numpy(),[.25,.5,.75]);support=np.searchsorted(edges,m.n_usable.to_numpy(),side='left')
    raw=family*4+support;values,strata=np.unique(raw,return_inverse=True)
    m['family']=family;m['support_bin']=support.astype(np.uint8);m['stratum']=strata.astype(np.uint8)
    finite=np.isfinite(m.capture_e)&np.isfinite(m.capture_n)
    blocks=np.zeros((len(m),2),np.int32);blocks[finite]=np.floor(m.loc[finite,['capture_e','capture_n']].to_numpy()/10000).astype(np.int32)
    blocks[~finite]=np.iinfo(np.int32).min
    b,bi=np.unique(blocks,axis=0,return_inverse=True);m['block']=bi.astype(np.int32)
    half=np.array([hashlib.sha256(f'2026101401:{a}:{c}'.encode()).digest()[0]&1 for a,c in b],np.uint8)
    m['geographic_half']=half[bi];m.loc[~finite,'geographic_half']=2
    m.to_parquet(target,index=False);save_array(out/'blocks.npy',b)
    r=dict(complete=True,rows=len(m),captures=int(m.capture_id.nunique()),known_groups=int(m.loc[m.group_id>=0,'group_id'].nunique()),unknown_group_views=int((m.group_id<0).sum()),nonfinite_coordinate_views=int((~finite).sum()),geographic_blocks=len(b),family_names=names,support_edges=edges.tolist(),strata_raw_values=values.tolist(),strata_n=np.bincount(strata).tolist(),strata_count=len(values),source_sha256=file_sha(RELEASE/'views.parquet'),artifact=artifact(target),unit='individual supported canonical view; all included; full-population selection; geographic halves descriptive only')
    write_json(receipt,r);log('METADATA',r['rows'],'views',r['strata_count'],'strata',r['geographic_blocks'],'blocks');return m,r

def ingest(out,dll,limit=None):
    started=time.monotonic();m,mr=metadata(out);manifest=read(RELEASE/'release/scores.json')
    assert manifest['model']==MODEL and manifest['view_scores']['views']==len(m) and manifest['axes']==D
    binding=dict(model=MODEL,manifest_sha256=file_sha(RELEASE/'release/scores.json'),registration_sha256=file_sha(REG),kernel=file_sha(CPP),producer=file_sha(__file__),metadata_sha256=mr['artifact']['sha256'])
    if (out/'INGEST_COMPLETE.json').exists():
        r=read(out/'INGEST_COMPLETE.json');assert r['binding']==binding;return
    if (out/'BINDING.json').exists():assert read(out/'BINDING.json')==binding
    else:write_json(out/'BINDING.json',binding)
    (out/'tiles').mkdir(exist_ok=True);files=manifest['view_scores']['files'];ns=mr['strata_count']
    # Histogram is reconstructed from verified tiles after an interruption;
    # original archives are never reread once their tile receipt is committed.
    h=np.zeros((ns,D,65536),np.uint32);offset=0;tiles=[];io_seconds=0.;hist_seconds=0.
    for t,start in enumerate(range(0,len(files),SHARDS_PER_TILE)):
        if limit is not None and t>=limit:break
        free_guard();p=out/'tiles'/f'{t:05d}.npy';rp=p.with_suffix('.json');entries=files[start:start+SHARDS_PER_TILE];ts=time.monotonic()
        if rp.exists():
            rec=read(rp);assert rec['source_entries']==entries and rec['start_row']==offset and file_sha(p)==rec['sha256']
            x=np.load(p);log('REUSE tile',t)
        else:
            chunks=[];checks=[];current=offset
            with ThreadPoolExecutor(max_workers=THREADS) as pool:
                for z in pool.map(read_score_entry,entries):
                    xpart=np.ascontiguousarray(z['scores']);n=len(xpart);meta=m.iloc[current:current+n]
                    assert xpart.dtype==np.float16 and xpart.shape==(n,D) and np.isfinite(xpart).all()
                    for key,col in [('global_index','global_index'),('capture_id','capture_id'),('support_bits','usable_bits'),('observed_cells','n_usable')]:assert np.array_equal(z[key],meta[col].to_numpy())
                    xpart[xpart==0]=0
                    chunks.append(xpart);current+=n;checks.append(z['identity'])
            x=np.concatenate(chunks);del chunks;save_array(p,x)
            rec=dict(tile=t,start_row=offset,rows=len(x),first_global_index=int(m.global_index.iloc[offset]),last_global_index=int(m.global_index.iloc[offset+len(x)-1]),source_entries=entries,source_full_hashes=checks,sha256=file_sha(p),bytes=p.stat().st_size)
            write_json(rp,rec)
        io_seconds+=time.monotonic()-ts;ts=time.monotonic()
        hist_call(dll,x,np.ascontiguousarray(m.stratum.to_numpy()[offset:offset+len(x)],np.uint8),h)
        hist_seconds+=time.monotonic()-ts;offset+=len(x);tiles.append(rec);del x
        log('INGEST tile',t+1,'/',(len(files)+SHARDS_PER_TILE-1)//SHARDS_PER_TILE,'rows',offset,'elapsed',round(time.monotonic()-started,1))
        write_json(out/'PROGRESS.json',dict(phase='ingest',completed_tiles=len(tiles),views=offset,total_views=len(m),seconds=time.monotonic()-started))
    if limit is not None and offset<len(m):
        write_json(out/'INGEST_BENCHMARK.json',dict(complete=True,views=offset,tiles=len(tiles),seconds=time.monotonic()-started,io_seconds=io_seconds,histogram_seconds=hist_seconds,histogram_bytes=h.nbytes,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,full_run_complete=False));return
    assert offset==len(m)
    assert np.array_equal(h.sum(axis=2,dtype=np.uint64),np.broadcast_to(np.array(mr['strata_n'])[:,None],(ns,D)))
    save_array(out/'histograms.npy',h);write_json(out/'TILES.json',tiles)
    write_json(out/'INGEST_COMPLETE.json',dict(complete=True,binding=binding,views=offset,tiles=len(tiles),histograms=artifact(out/'histograms.npy'),seconds=time.monotonic()-started,io_seconds=io_seconds,histogram_seconds=hist_seconds,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_archives_read_once=True));log('INGEST COMPLETE')

def index(out,dll):
    if (out/'INDEX_COMPLETE.json').exists():return
    started=time.monotonic();assert read(out/'INGEST_COMPLETE.json')['complete']
    h=np.load(out/'histograms.npy',mmap_mode='r');ns=len(h);qs=np.array([[t,1-t] for t in TAILS]).ravel();thresholds=np.zeros((3,2,D))
    for a in range(D):thresholds[:,:,a]=quantiles_from_hist(h[:,a].sum(axis=0,dtype=np.uint64),qs).reshape(3,2)
    save_array(out/'thresholds.npy',thresholds)
    marginal=np.zeros((3,M,ns),np.uint64)
    for tail in range(3):
        for a in range(D):
            for pole in (0,1):
                mask=VALUES<=thresholds[tail,pole,a] if pole==0 else VALUES>=thresholds[tail,pole,a]
                marginal[tail,2*a+pole]=h[:,a,mask].sum(axis=1,dtype=np.uint64)
    save_array(out/'stratum_marginals.npy',marginal);del h
    (out/'bits').mkdir(exist_ok=True)
    for rec in read(out/'TILES.json'):
        t=rec['tile'];rp=out/'bits'/f'{t:05d}.json'
        if rp.exists():continue
        free_guard();x=np.load(out/'tiles'/f'{t:05d}.npy',mmap_mode='r');n=len(x);arts=[]
        for tail in range(3):
            p=out/'bits'/f'{t:05d}_t{tail}.npy';b=np.zeros((M,(n+63)//64),np.uint64)
            for a0 in range(0,D,32):
                a1=min(D,a0+32);v=np.asarray(x[:,a0:a1],np.float32).T
                b[2*a0:2*a1:2]=packed(v<=thresholds[tail,0,a0:a1,None]);b[2*a0+1:2*a1:2]=packed(v>=thresholds[tail,1,a0:a1,None])
            save_array(p,b);arts.append(artifact(p));del b
        write_json(rp,dict(complete=True,tile=t,rows=n,artifacts=arts,thresholds_sha256=file_sha(out/'thresholds.npy')))
        log('INDEX tile',t+1)
    write_json(out/'INDEX_COMPLETE.json',dict(complete=True,seconds=time.monotonic()-started,thresholds=artifact(out/'thresholds.npy'),marginals=artifact(out/'stratum_marginals.npy'),population_quantiles='exact linear interpolation over all numeric float16 view scores; signed zeros canonicalized; inclusive ties',tails=TAILS))

def screen(out,dll,limit=None):
    if (out/'SCREEN_COMPLETE.json').exists():return
    assert read(out/'INDEX_COMPLETE.json')['complete'];started=time.monotonic();(out/'pair_tiles').mkdir(exist_ok=True)
    total=np.zeros((M,M),np.uint64);checks=[];seconds=0.;tiles=read(out/'TILES.json')
    for k,rec in enumerate(tiles):
        if limit is not None and k>=limit:break
        t=rec['tile'];p=out/'pair_tiles'/f'{t:05d}.npy';rp=p.with_suffix('.json')
        if rp.exists():
            r=read(rp);assert r['sha256']==file_sha(p);count=np.load(p)
        else:
            b=np.load(out/'bits'/f'{t:05d}_t1.npy');ts=time.monotonic();count=intersect(dll,b);dt=time.monotonic()-ts;seconds+=dt
            # Independently unpack deterministic pairs, including word padding.
            rng=np.random.default_rng(994+t)
            for a,c in rng.integers(0,M,(8,2)):
                actual=int(np.unpackbits((b[a]&b[c]).view(np.uint8),bitorder='little')[:rec['rows']].sum());assert actual==int(count[a,c])
            save_array(p,count);write_json(rp,dict(complete=True,tile=t,rows=rec['rows'],kernel_seconds=dt,sha256=file_sha(p),eight_unpacked_pair_checks=True));log('PAIR tile',t+1,'seconds',round(dt,2))
        total+=count;checks.append(t)
    if limit is not None and len(checks)<len(tiles):
        write_json(out/'PAIR_BENCHMARK.json',dict(complete=True,tiles=len(checks),kernel_seconds=seconds,seconds=time.monotonic()-started,full_run_complete=False));return
    marg=np.load(out/'stratum_marginals.npy')[1].astype(float);ns=np.array(read(out/'METADATA.json')['strata_n'],float)
    assert np.array_equal(np.diag(total),marg.sum(axis=1))
    with threadpool_limits(4):expected=(marg/ns)@marg.T
    save_array(out/'pair_counts.npy',total.astype(np.uint32));save_array(out/'pair_expected.npy',expected)
    excess=total-expected;eligible=(total>=100)&(total>=1.25*expected)&(excess>0)
    for a in range(D):eligible[2*a:2*a+2,2*a:2*a+2]=False
    score=np.where(eligible,excess,-np.inf);best=score.argmax(axis=1)
    new={tuple(sorted((a,int(b)))) for a,b in enumerate(best) if np.isfinite(score[a,b])}
    prior=read(Path.home()/'.cache/landscape-signatures/national-structure-20261013/NOMINATIONS.json')
    old={tuple(p['features']) for p in prior['pairs']};allpairs=sorted(new|old,key=lambda ab:(-excess[ab],ab))
    q=np.load(out/'thresholds.npy');records=[]
    for i,(a,b) in enumerate(allpairs):records.append(dict(id=f'I{i:04d}',features=[a,b],axes=[a//2,b//2],poles=['high' if a%2 else 'low','high' if b%2 else 'low'],thresholds=[float(q[1,a%2,a//2]),float(q[1,b%2,b//2])],new_nomination=(a,b) in new,prior_pair=(a,b) in old,joint_count=int(total[a,b]),expected_independence=float(expected[a,b]),excess=float(excess[a,b]),lift=float(total[a,b]/expected[a,b]) if expected[a,b]>0 else None))
    write_json(out/'NOMINATIONS.json',dict(complete=True,unit='individual photograph, all-population exploratory nomination',pairs=records,new_nominations=len(new),prior_pairs=len(old),new_only=len(new-old),overlap=len(new&old),total_control_pairs=len(allpairs)))
    write_json(out/'POLE_COVERAGE.json',[dict(feature=a,partner=int(best[a]) if np.isfinite(score[a,best[a]]) else None) for a in range(M)])
    write_json(out/'SCREEN_COMPLETE.json',dict(complete=True,population=read(out/'METADATA.json')['rows'],distinct_axis_signed_pairs=2*D*(D-1),eligible_pairs=int(np.triu(eligible,1).sum()),new_nominations=len(new),prior_pairs=len(old),new_only=len(new-old),overlap=len(new&old),controls=len(allpairs),seconds=time.monotonic()-started,kernel_seconds_new_tiles=seconds,tiles=len(tiles),stratified_expectation='source family x support quartile; same-population descriptive independence',every_tile_eight_unpacked_checks=True,counts=artifact(out/'pair_counts.npy'),expected=artifact(out/'pair_expected.npy')));log('SCREEN COMPLETE',len(new),'new nominations',len(new-old),'absent prior')

def main():
    import sys
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['certify','ingest','index','screen','run']);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--limit-tiles',type=int);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.phase!='certify':
        sys.stdout=(a.out/'execution.log').open('a',buffering=1);sys.stderr=sys.stdout
    dll=lib(a.out);certify(a.out,dll)
    if a.phase=='certify':certify(a.out,dll)
    elif a.phase=='ingest':ingest(a.out,dll,a.limit_tiles)
    elif a.phase=='index':index(a.out,dll)
    elif a.phase=='screen':screen(a.out,dll,a.limit_tiles)
    else:certify(a.out,dll);ingest(a.out,dll);index(a.out,dll);screen(a.out,dll)
if __name__=='__main__':main()
