#!/usr/bin/env python3
"""Paired self-mask calibration of partial and intact exterior ViT-L views."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import reconstruct_exterior_mask_v1 as R
from isolated_signal_reconstruction import load_decoder

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/comparability'
SPEC=ROOT/'v2/masked_view_comparability_20260925.md'
SOURCE=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_primary'
MAN=ROOT/'graph_pipeline/outputs_v2_vitl_iso/manifest.parquet'
SEED=20260925
N,D=B.N,B.D

def sha(path):return M.sha(path)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def fold(block):return int.from_bytes(hashlib.sha256(f'{SEED}:{block}'.encode()).digest()[:4],'little')%5

def battery():
    bits=np.array([np.uint64(0xffffffffffffffff),np.uint64(0xff)],dtype=np.uint64)
    u=R.unpack(bits)
    assert u.shape==(2,64) and u[0].all() and u[1].sum()==8
    x=(~u).astype(np.float32)
    assert not x[0].any() and x[1].sum()==56
    q=np.array([[1.,0.],[0.,1.],[1.,1.]],np.float32)
    full=q/np.linalg.norm(q,axis=1,keepdims=True)
    assert np.allclose(full[0],q[0]) and np.isfinite(full).all()
    assert len({fold(i) for i in range(100)})==5
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=4,
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('masked-view bridge battery PASS 4',flush=True)

def receipt_inputs():
    return {str(p):sha(p) for p in [SPEC,Path(__file__),
        M.OUT/'complete.json',SOURCE/'complete.json',B.INDEX/'inventory.json']}

def prepare():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):sha(p) for p in [SPEC,Path(__file__)]}
    inputs=receipt_inputs()
    if (OUT/'prepared.json').exists():
        old=json.loads((OUT/'prepared.json').read_text())
        assert old['inputs']==inputs and sha(OUT/'pairs.parquet')==old['pairs_sha256']
        print('bridge sample checkpoint verified',flush=True);return
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    count=np.load(M.OUT/'retained_regions.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    assert len(count)==len(bits)==N
    family=defaultdict(list);start=0
    for item in inv:
        end=start+int(item['frames']);a=count[start:end]
        if int((a==64).sum())>=64 and int(((a>=8)&(a<64)).sum())>=64:
            key=item['stem'].rsplit('-',1)[0]
            family[key].append((item['stem'],start,end))
        start=end
    assert start==N and len(family)==8
    rng=np.random.default_rng(SEED);selected=[]
    for key,shards in sorted(family.items()):
        chosen=rng.choice(len(shards),size=min(8,len(shards)),replace=False)
        selected.extend((key,*shards[int(j)]) for j in chosen)
    records=[];image_rows=set();tiers=[(8,15),(16,31),(32,47),(48,63)]
    for key,stem,start,end in selected:
        a=np.asarray(count[start:end]);full=np.flatnonzero(a==64)
        partial=np.flatnonzero((a>=8)&(a<64))
        chosen=rng.choice(full,size=64,replace=False)
        buckets=[partial[(a[partial]>=lo)&(a[partial]<=hi)] for lo,hi in tiers]
        for j in chosen:
            row=start+int(j);image_rows.add(row)
            records.append(dict(stem=stem,source_family=key,original_row=row,
                local_row=int(j),mask_hex='ffffffffffffffff',retained=64,
                footprint_tier='identity'))
            for t,bucket in enumerate(buckets):
                pool=bucket if len(bucket) else partial
                p=int(rng.choice(pool));mask=int(bits[start+p])
                assert 8<=mask.bit_count()<64
                records.append(dict(stem=stem,source_family=key,original_row=row,
                    local_row=int(j),mask_hex=f'{mask:016x}',retained=mask.bit_count(),
                    footprint_tier=f'{tiers[t][0]}-{tiers[t][1]}' if len(bucket) else 'fallback'))
    wanted=pa.array(sorted(image_rows),type=pa.int64())
    mf=pq.ParquetFile(MAN);meta=[]
    for rg in range(mf.num_row_groups):
        t=mf.read_row_group(rg,columns=['global_index','image_uid',
            'lv95_easting','lv95_northing','source'])
        z=t.filter(pc.is_in(t['global_index'],value_set=wanted))
        if len(z):meta.append(z.to_pandas())
    meta=pd.concat(meta,ignore_index=True)
    assert len(meta)==len(image_rows) and meta.global_index.is_unique
    m=meta.set_index('global_index')
    pairs=pd.DataFrame(records)
    pairs['image_uid']=m.loc[pairs.original_row,'image_uid'].to_numpy()
    pairs['source']=m.loc[pairs.original_row,'source'].to_numpy()
    pairs['easting']=m.loc[pairs.original_row,'lv95_easting'].to_numpy()
    pairs['northing']=m.loc[pairs.original_row,'lv95_northing'].to_numpy()
    assert np.isfinite(pairs[['easting','northing']]).all().all()
    bx=np.floor(pairs.easting.to_numpy()/5000).astype(np.int64)
    by=np.floor(pairs.northing.to_numpy()/5000).astype(np.int64)
    pairs['block']=(bx<<32)|(by&0xffffffff)
    pairs['fold']=[fold(v) for v in pairs.block]
    pairs=pairs.sort_values(['stem','original_row','retained','mask_hex'],
        kind='stable').reset_index(drop=True)
    assert len(pairs)==len(image_rows)*5
    assert pairs.loc[pairs.retained==64,'original_row'].is_unique
    assert set(pairs.fold)==set(range(5))
    pairs.to_parquet(OUT/'pairs.parquet',index=False)
    report=dict(complete=True,images=len(image_rows),pairs=len(pairs),
        source_families={str(k):int(v) for k,v in pairs.source_family.value_counts().items()},
        folds={str(k):int(v) for k,v in pairs.fold.value_counts().items()},
        count_tiers={str(k):int(v) for k,v in pairs.footprint_tier.value_counts().items()},
        pairs_sha256=sha(OUT/'pairs.parquet'),inputs=inputs,
        scope='Source-balanced eight shards per family; deterministic self-mask pilot, not national weighting')
    M.save(OUT/'prepared.json',report)
    print('bridge sample ready',report['images'],'images',report['pairs'],'pairs',flush=True)

def compute():
    p=json.loads((OUT/'prepared.json').read_text())
    assert p['complete'] and sha(OUT/'pairs.parquet')==p['pairs_sha256']
    if (OUT/'computed.json').exists():
        r=json.loads((OUT/'computed.json').read_text())
        assert r['prepared_sha256']==sha(OUT/'prepared.json')
        assert sha(OUT/'masked.npy')==r['masked_sha256']
        print('bridge pairs checkpoint verified',flush=True);return
    df=pd.read_parquet(OUT/'pairs.parquet')
    W,b=load_decoder(B.PARAMS)
    target=np.lib.format.open_memmap(OUT/'masked.npy',mode='w+',
        dtype=np.float32,shape=(len(df),D))
    full=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,
        mode='r',shape=(N,D))
    checks=0;parts=[]
    for no,(stem,g) in enumerate(df.groupby('stem',sort=False),1):
        gi=np.load(B.CODES/f'{stem}.global_index.npy',mmap_mode='r')
        Rcodes=B.csr(B.CODES/f'{stem}.codes.npz',len(gi)*64)
        local=g.local_row.to_numpy(np.int64)
        assert np.array_equal(np.asarray(gi[local]),g.original_row.to_numpy())
        masks=np.array([int(s,16) for s in g.mask_hex],dtype=np.uint64)
        keep=R.unpack(masks)
        rows=(local[:,None]*64+np.arange(64)[None,:]).reshape(-1)
        pooled,n=R.pool_codes(Rcodes[rows],keep)
        assert np.array_equal(n,g.retained.to_numpy())
        z=np.asarray(pooled@W,np.float32)+b
        norms=np.linalg.norm(z,axis=1)
        assert np.isfinite(z).all() and (norms>0).all()
        z/=norms[:,None]
        intact=n==64
        ref=np.asarray(full[g.original_row.to_numpy()],np.float32)
        if intact.any():
            assert np.max(np.abs(z[intact]-ref[intact]))<.002
            z[intact]=ref[intact]
            checks+=int(intact.sum())
        target[g.index.to_numpy()]=z
        target.flush();parts.append(dict(stem=stem,pairs=len(g),identity=int(intact.sum()),
            output_sha256=digest(target[g.index.to_numpy()])))
        if no%8==0:print('bridge decoded',no,'/',df.stem.nunique(),flush=True)
    assert checks==p['images']
    M.save(OUT/'computed.json',dict(complete=True,pairs=len(df),identity_exact=checks,
        prepared_sha256=sha(OUT/'prepared.json'),masked_sha256=sha(OUT/'masked.npy'),
        decoder_sha256=sha(B.PARAMS),parts=parts))
    print('bridge paired vectors ready',len(df),flush=True)

def metrics(ref,raw,cal):
    dot=lambda z:np.einsum('ij,ij->i',ref,z)
    a=1-dot(raw);b=1-dot(cal)
    return dict(n=len(a),raw_median=float(np.median(a)),corrected_median=float(np.median(b)),
        raw_mean=float(np.mean(a)),corrected_mean=float(np.mean(b)),
        median_ratio=float(np.median(b)/max(np.median(a),1e-9)),
        improved_fraction=float(np.mean(b<a)))

def fit():
    c=json.loads((OUT/'computed.json').read_text())
    assert c['complete'] and sha(OUT/'masked.npy')==c['masked_sha256']
    if (OUT/'fit.json').exists():
        r=json.loads((OUT/'fit.json').read_text())
        assert r['computed_sha256']==sha(OUT/'computed.json')
        assert sha(OUT/'coefficients.npy')==r['coefficients_sha256']
        print('bridge fit checkpoint verified',flush=True);return
    df=pd.read_parquet(OUT/'pairs.parquet')
    raw=np.load(OUT/'masked.npy',mmap_mode='r')
    full=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,
        mode='r',shape=(N,D))
    ref=np.asarray(full[df.original_row.to_numpy(np.int64)],np.float32)
    mask=np.array([int(s,16) for s in df.mask_hex],dtype=np.uint64)
    X=(~R.unpack(mask)).astype(np.float32)
    partial=df.retained.to_numpy()<64
    assert not X[~partial].any() and np.array_equal(raw[~partial],ref[~partial])
    folds=df.fold.to_numpy();train=partial&(folds>=2);val=partial&(folds==1);test=partial&(folds==0)
    assert min(train.sum(),val.sum(),test.sum())>100
    Y=ref[train]-raw[train]
    xx=X[train].T@X[train];xy=X[train].T@Y
    trials=[];solutions={}
    for alpha in [10.,100.,1000.,10000.]:
        coef=np.linalg.solve(xx+alpha*np.eye(64),xy).astype(np.float32)
        q=np.asarray(raw[val])+X[val]@coef
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        m=metrics(ref[val],np.asarray(raw[val]),q)
        trials.append(dict(alpha=alpha,**m));solutions[alpha]=coef
    chosen=min(trials,key=lambda z:(z['corrected_mean'],-z['alpha']))['alpha']
    coef=solutions[chosen]
    np.save(OUT/'coefficients.npy',coef)
    q=np.asarray(raw[test])+X[test]@coef
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    base=metrics(ref[test],np.asarray(raw[test]),q)
    tt=df.loc[test].reset_index(drop=True)
    strat={}
    for col in ['source_family','footprint_tier']:
        strat[col]={}
        for name,ix in tt.groupby(col).groups.items():
            j=np.asarray(list(ix),np.int64)
            strat[col][str(name)]=metrics(ref[test][j],np.asarray(raw[test])[j],q[j])
    with np.load(ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/explanatory_axes_20260925/axes_k16.npz') as z:
        basis=z['pca_basis'].astype(np.float32)
    drift_raw=(ref[test]-raw[test])@basis
    drift_cal=(ref[test]-q)@basis
    axis=dict(raw_rms=float(np.sqrt(np.mean(drift_raw**2))),
              corrected_rms=float(np.sqrt(np.mean(drift_cal**2))))
    train_images=df.loc[(df.retained==64)&(folds>=2),'original_row'].to_numpy()
    anchor=np.asarray(full[np.random.default_rng(SEED).choice(train_images,
        size=min(256,len(train_images)),replace=False)],np.float32)
    def top10(z):return np.argsort(-(z@anchor.T),axis=1)[:,:10]
    base_top=top10(ref[test]);raw_top=top10(np.asarray(raw[test]));cal_top=top10(q)
    overlap=lambda t:float(np.mean([len(set(a)&set(b))/10 for a,b in zip(base_top,t)]))
    retrieval=dict(raw_top10_overlap=overlap(raw_top),corrected_top10_overlap=overlap(cal_top))
    source_ok=all(v['median_ratio']<=1.10 for v in strat['source_family'].values())
    tier_ok=all(v['median_ratio']<=1.05 for v in strat['footprint_tier'].values())
    passed=(base['median_ratio']<=.90 and source_ok and tier_ok and
            axis['corrected_rms']<=axis['raw_rms'] and
            retrieval['corrected_top10_overlap']>=retrieval['raw_top10_overlap'])
    report=dict(complete=True,bridge_pass=bool(passed),alpha=float(chosen),
        train_pairs=int(train.sum()),validation_pairs=int(val.sum()),test_pairs=int(test.sum()),
        validation_trials=trials,test=base,test_strata=strat,axis_drift=axis,
        anchor_retrieval=retrieval,source_gate=source_ok,tier_gate=tier_ok,
        coefficients_sha256=sha(OUT/'coefficients.npy'),
        computed_sha256=sha(OUT/'computed.json'),
        interpretation='Paired intact-photo self-mask measurement correction; cannot infer unseen exterior content')
    M.save(OUT/'fit.json',report)
    print('bridge held-out result',json.dumps({k:report[k] for k in ['bridge_pass','alpha','test','axis_drift','anchor_retrieval']}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','compute','fit']);a=ap.parse_args()
    {'battery':battery,'prepare':prepare,'compute':compute,'fit':fit}[a.stage]()
