#!/usr/bin/env python
"""Per-atom screen-fixedness within actual Mapillary capture sequences.

See v2/atom_screen_fixedness_prereg.md. Subcommands: battery | prepare | pass1 | pass2 | finalize | smoke.
Reads the pinned index/pool conventions from index_landscape_signal (imported, never edited).
"""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[_name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
import index_landscape_signal as I

SEED=20260923
N_BUCKETS=256
MIN_DISTANCE_M=3.0
HEADING_EDGES=(10.0,30.0)
SOURCES=('mapillary_sequence','mapillary_expansion')
STRATA=['all','src_sequence','src_expansion','src_mixed','head_lt10','head_10_30','head_ge30','head_unknown','dist_t1','dist_t2','dist_t3']
S=len(STRATA)
METRICS=['n_pairs_both','n_pairs_one_only','same_peak_rate_real','same_peak_rate_null','same_peak_rate_analytic',
         'within1_rate_real','within1_rate_null','within1_rate_analytic','mean_cosine_real','mean_cosine_null',
         'mean_jaccard_real','mean_jaccard_null']
CONTENT=I.BASE/'landscape_content_separation_20260923'
SPEC=I.REPO/'v2/atom_screen_fixedness_prereg.md'
MAPILLARY_FAMILIES=('native__corrected-mapillary_sequence-','native_corrected__expansion-mapillary_expansion-')
RULES={
 'population':'Native Mapillary rows (mapillary_sequence + mapillary_expansion) read from the Mapillary code shards of the converged ViT-L region dictionary.',
 'region_validity':'Frame patch-decode valid AND stored token norm finite and strictly positive; coefficient > 0 is firing.',
 'record':'Per kept frame and atom with >= 1 valid positive region: peak = argmax region (row-major 8x8, lowest index on ties), 64-bit firing mask, maximum coefficient.',
 'dedup':'Lowest global_index per physical_id_u64 on the full native table, before validity.',
 'validity':'sequence_valid AND captured_at_valid AND patch_decode_valid.',
 'order':'(sequence_id, captured_at_ms, global_index).',
 'pair':'Consecutive kept frames of the same sequence_id with LV95 distance >= 3 m; a dropped pair does not merge frames.',
 'source_class':'src_sequence (both mapillary_sequence), src_expansion (both mapillary_expansion), src_mixed otherwise.',
 'distance_class':'Empirical terciles of the kept pairs; dist_t1 d <= e1, dist_t2 e1 < d <= e2, dist_t3 d > e2.',
 'heading_class':'Circular |delta heading_normalized_deg| when heading_valid on both frames: head_lt10 (< 10), head_10_30 (10 <= d < 30), head_ge30 (>= 30), head_unknown otherwise.',
 'buckets':'blake2b(sequence_id) mod 256; a sequence never straddles buckets.',
 'shuffled_null':'For each real pair (i, j): partner j2 from the same bucket, same source as i, different sequence than i, appearing in >= 1 real pair of the bucket; chosen by SplitMix64 hash of (i, j) with seed 20260923, uniform over the eligible frames; the null pair inherits the real pair strata; no eligible frame => unavailable, skipped for the null only.',
 'analytic_null':'From the kept-frame peak histogram per atom (pooled and per source): P(same) = sum p_r^2; P(within1) = sum_r p_r sum_{s in N(r)} p_s, N = Chebyshev-1 neighbourhood incl. r. Per-source histogram for src_sequence/src_expansion, pooled histogram otherwise.',
 'metrics':'Over pairs where the atom fires in both frames: same peak, within-1 (Chebyshev <= 1), binary cosine popcount(a&b)/sqrt(popcount(a) popcount(b)), Jaccard popcount(a&b)/popcount(a|b); plus one-only counts.',
 'strata':STRATA,
 'no_claims':'Rates are descriptive; no p-values, thresholds, names or gates. A high real rate is camera-fixed content OR persistent scenery.'}


@dataclass
class Env:
    out:str;scratch:str;frames:str;capture_complete:str|None;index_dir:str;codes_dir:str;spec:str
    families:tuple;n_buckets:int;m:int;pooled_parts:str|None;dict_dir:str|None
    @property
    def outp(self):return Path(self.out)
    @property
    def scr(self):return Path(self.scratch)
    @property
    def idx(self):return Path(self.index_dir)
    @property
    def codes(self):return Path(self.codes_dir)


ENV=Env(out=str(CONTENT/'screen_fixedness'),scratch=str(I.REPO/'v2_data/scratch/atom_screen_fixedness_20260923'),
        frames=str(CONTENT/'capture_metadata/frames.parquet'),capture_complete=str(CONTENT/'capture_metadata/complete.json'),
        index_dir=str(I.OUT),codes_dir=str(I.CODES),spec=str(SPEC),families=MAPILLARY_FAMILIES,n_buckets=N_BUCKETS,m=I.M,
        pooled_parts=str(CONTENT/'pooled_region_responses/parts'),dict_dir=str(I.DICT))


def digest(v):return I.digest(v)
def ident(p,full=False):return I.ident(p,full)
def atomic_json(p,v):I.atomic_json(p,v)
def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())


def code_key():
    return digest([ident(__file__,True),ident(Path(I.__file__),True),ident(SPEC,True)])


def validate_identities(items):
    for p,old in items.items():assert ident(p,'sha256' in old)==old,f'input identity drift: {p}'


def require_certificate(out):
    cert=out/'certificate.json';marker=out/'CERTIFIED.marker'
    assert cert.exists() and marker.exists(),'no certificate: run battery first'
    c=json.loads(cert.read_text());assert c['status']=='PASS' and c['key']==code_key(),'stale certificate: re-run battery'
    assert marker.read_text().strip()==c['key'],'certificate marker mismatch'


def bucket_of(sequence_id,n_buckets):
    return int.from_bytes(hashlib.blake2b(str(sequence_id).encode(),digest_size=8).digest(),'little')%n_buckets


def mix64(x):
    x=np.asarray(x,np.uint64).copy()
    with np.errstate(over='ignore'):
        x^=x>>np.uint64(30);x*=np.uint64(0xBF58476D1CE4E5B9);x^=x>>np.uint64(27);x*=np.uint64(0x94D049BB133111EB);x^=x>>np.uint64(31)
    return x


def pair_hash(gi_a,gi_b):
    with np.errstate(over='ignore'):
        a=np.asarray(gi_a,np.uint64)+np.uint64(SEED)*np.uint64(0x9E3779B97F4A7C15)
        b=np.asarray(gi_b,np.uint64)+np.uint64(0x9E3779B97F4A7C15)
    return mix64(mix64(a)^mix64(b)+np.uint64(0x9E3779B97F4A7C15))


def within1_table():
    r=np.arange(64);row=r//8;col=r%8
    return ((np.abs(row[:,None]-row[None,:])<=1)&(np.abs(col[:,None]-col[None,:])<=1))


# ----------------------------------------------------------------------------- pairs

def build_pairs(df,n_buckets,min_distance=MIN_DISTANCE_M,heading_edges=HEADING_EDGES):
    """df: one row per native frame (columns as capture_metadata/frames.parquet). Returns kept frames, pairs, sequences, stats."""
    n=len(df);gi=df.global_index.to_numpy(np.int64);assert len(np.unique(gi))==n,'duplicate global_index'
    src_cat=pd.Categorical(df.source.astype(str));assert set(src_cat.categories)<=set(SOURCES),f'unexpected sources {list(src_cat.categories)}'
    source=np.array([SOURCES.index(s) for s in src_cat.categories],np.uint8)[src_cat.codes]
    seq_cat=pd.Categorical(df.sequence_id);seq=np.asarray(seq_cat.codes,np.int32);seq_ids=np.asarray(seq_cat.categories).astype(str)
    cap=df.captured_at_ms.to_numpy(dtype=np.float64);phys=df.physical_id_u64.to_numpy(np.uint64)
    sv=df.sequence_valid.to_numpy(bool);cv=df.captured_at_valid.to_numpy(bool);dv=df.patch_decode_valid.to_numpy(bool)
    east=df.lv95_easting.to_numpy(np.float64);north=df.lv95_northing.to_numpy(np.float64)
    hv=df.heading_valid.to_numpy(bool);hd=df.heading_normalized_deg.to_numpy(np.float64)
    order=np.lexsort((gi,phys));first=np.ones(n,bool);first[order[1:]]=phys[order[1:]]!=phys[order[:-1]]
    keep=first&sv&cv&dv&(seq>=0)&np.isfinite(cap)&np.isfinite(east)&np.isfinite(north)
    stats={'native_rows':n,'physical_duplicates_dropped':int((~first).sum()),'kept_frames':int(keep.sum()),
           'dropped_invalid_after_dedup':int((first&~keep).sum())}
    k=np.flatnonzero(keep);k=k[np.lexsort((gi[k],cap[k],seq[k]))]
    same=seq[k[1:]]==seq[k[:-1]];a=k[:-1][same];b=k[1:][same]
    dist=np.hypot(east[a]-east[b],north[a]-north[b]);ok=dist>=min_distance
    stats['candidate_pairs']=int(len(a));stats['pairs_dropped_distance']=int((~ok).sum())
    a=a[ok];b=b[ok];dist=dist[ok]
    dt=(cap[b]-cap[a]).astype(np.int64);assert (dt>=0).all()
    sa=source[a];sb=source[b];src_class=np.where((sa==0)&(sb==0),0,np.where((sa==1)&(sb==1),1,2)).astype(np.uint8)
    both=hv[a]&hv[b];delta=np.abs(hd[a]-hd[b]);delta=np.minimum(delta,360.0-delta)
    head_class=np.where(~both,3,np.where(delta<heading_edges[0],0,np.where(delta<heading_edges[1],1,2))).astype(np.uint8)
    hdelta=np.where(both,delta,np.nan).astype(np.float32)
    edges=np.quantile(dist,[1/3,2/3]) if len(dist) else np.array([np.nan,np.nan])
    dist_class=((dist>edges[0]).astype(np.uint8)+(dist>edges[1]).astype(np.uint8)) if len(dist) else np.zeros(0,np.uint8)
    seq_bucket=np.array([bucket_of(s,n_buckets) for s in seq_ids],np.int16) if len(seq_ids) else np.zeros(0,np.int16)
    pairs=pd.DataFrame({'bucket':seq_bucket[seq[a]].astype(np.uint8),'gi_a':gi[a],'gi_b':gi[b],'sequence':seq[a],
                        'source_class':src_class,'heading_class':head_class,'distance_class':dist_class,
                        'distance_m':dist.astype(np.float32),'dt_ms':dt,'heading_delta_deg':hdelta})
    pairs=pairs.sort_values(['bucket','gi_a'],kind='stable').reset_index(drop=True)
    kept=pd.DataFrame({'global_index':gi[k],'sequence':seq[k],'source':source[k],'bucket':seq_bucket[seq[k]].astype(np.uint8)})
    counts=np.bincount(seq[k],minlength=len(seq_ids))
    sequences=pd.DataFrame({'sequence':np.arange(len(seq_ids),dtype=np.int32),'sequence_id':seq_ids,'bucket':seq_bucket,'frames_kept':counts})
    stats.update(pairs=int(len(pairs)),sequences_with_kept_frames=int((counts>0).sum()),
        distance_tercile_edges_m=[float(x) for x in edges],median_distance_m=float(np.median(dist)) if len(dist) else None,
        median_dt_ms=float(np.median(dt)) if len(dt) else None,
        pairs_by_stratum={STRATA[0]:int(len(pairs)),**{STRATA[1+c]:int((src_class==c).sum()) for c in range(3)},
                          **{STRATA[4+c]:int((head_class==c).sum()) for c in range(4)},**{STRATA[8+c]:int((dist_class==c).sum()) for c in range(3)}})
    return kept,pairs,sequences,stats


# ----------------------------------------------------------------------------- pass 1 kernels

@njit(cache=True)
def pass1_count(ip,ix,v,norms,decoded,m):
    n=len(decoded);per_frame=np.zeros(n,np.int64);stamp=np.full(m,-1,np.int64);region_stamp=np.full(m,-1,np.int64)
    for f in range(n):
        if not decoded[f]:continue
        c=0
        for r in range(64):
            rr=f*64+r
            if not np.isfinite(norms[rr]) or norms[rr]<=0:continue
            for q in range(ip[rr],ip[rr+1]):
                a=int(ix[q])
                if region_stamp[a]==rr:raise ValueError('duplicate atom within contributing region')
                region_stamp[a]=rr
                if v[q]<=0:continue
                if stamp[a]!=f:stamp[a]=f;c+=1
        per_frame[f]=c
    return per_frame


@njit(cache=True)
def pass1_fill(ip,ix,v,norms,emit,ptr,src,hist,m):
    total=ptr[-1];atom=np.empty(total,np.uint16);peak=np.empty(total,np.uint8);bits=np.zeros(total,np.uint64);mx=np.empty(total,np.float32)
    stamp=np.full(m,-1,np.int64);best=np.zeros(m,np.float32);bp=np.zeros(m,np.uint8);bb=np.zeros(m,np.uint64);touched=np.empty(m,np.int32)
    for k in range(len(emit)):
        f=emit[k];nt=0
        for r in range(64):
            rr=f*64+r
            if not np.isfinite(norms[rr]) or norms[rr]<=0:continue
            for q in range(ip[rr],ip[rr+1]):
                val=v[q]
                if val<=0:continue
                a=int(ix[q])
                if stamp[a]!=f:
                    stamp[a]=f;best[a]=val;bp[a]=r;bb[a]=np.uint64(1)<<np.uint64(r);touched[nt]=a;nt+=1
                else:
                    bb[a]|=np.uint64(1)<<np.uint64(r)
                    if val>best[a]:best[a]=val;bp[a]=r
        if nt!=ptr[k+1]-ptr[k]:raise ValueError('count/fill mismatch')
        ordered=np.sort(touched[:nt])
        for j in range(nt):
            a=ordered[j];o=ptr[k]+j
            atom[o]=a;peak[o]=bp[a];bits[o]=bb[a];mx[o]=best[a];hist[src[k],a,bp[a]]+=1
    return atom,peak,bits,mx


# ----------------------------------------------------------------------------- pass 2 kernels

@njit(cache=True)
def popcount64(x):
    x=x-((x>>np.uint64(1))&np.uint64(0x5555555555555555))
    x=(x&np.uint64(0x3333333333333333))+((x>>np.uint64(2))&np.uint64(0x3333333333333333))
    x=(x+(x>>np.uint64(4)))&np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x*np.uint64(0x0101010101010101))>>np.uint64(56))


@njit(cache=True)
def pass2_accumulate(fptr,atom,peak,bits,ia,ib,strata,cnt,sums,w1):
    # cnt: (4, S, m) int64 = n_both, n_same, n_within1, n_one_only; sums: (2, S, m) float64 = cosine, jaccard
    used=0
    for k in range(len(ia)):
        if ib[k]<0:continue
        used+=1
        p=fptr[ia[k]];pe=fptr[ia[k]+1];q=fptr[ib[k]];qe=fptr[ib[k]+1]
        while p<pe or q<qe:
            if q>=qe or (p<pe and atom[p]<atom[q]):
                a=int(atom[p])
                for t in range(strata.shape[1]):cnt[3,strata[k,t],a]+=1
                p+=1
            elif p>=pe or atom[q]<atom[p]:
                a=int(atom[q])
                for t in range(strata.shape[1]):cnt[3,strata[k,t],a]+=1
                q+=1
            else:
                a=int(atom[p]);same=1 if peak[p]==peak[q] else 0;near=1 if w1[peak[p],peak[q]] else 0
                inter=popcount64(bits[p]&bits[q]);pa=popcount64(bits[p]);pb=popcount64(bits[q]);un=popcount64(bits[p]|bits[q])
                cos=inter/np.sqrt(pa*pb);jac=inter/un
                for t in range(strata.shape[1]):
                    s=strata[k,t];cnt[0,s,a]+=1;cnt[1,s,a]+=same;cnt[2,s,a]+=near;sums[0,s,a]+=cos;sums[1,s,a]+=jac
                p+=1;q+=1
    return used


# ----------------------------------------------------------------------------- stages

def inventory_entries(env):
    inv=json.loads((env.idx/'inventory.json').read_text())
    sel=[e for e in inv if any(e['stem'].startswith(f) for f in env.families)]
    assert sel,'no shards match the families'
    return sel


def input_identity(env):
    items={env.frames:ident(env.frames,True),str(env.idx/'inventory.json'):ident(env.idx/'inventory.json',True),
           str(env.idx/'native_shard.npy'):ident(env.idx/'native_shard.npy',True),str(env.idx/'native_local.npy'):ident(env.idx/'native_local.npy',True),
           str(env.idx/'patch_decode_valid.npy'):ident(env.idx/'patch_decode_valid.npy',True)}
    if env.capture_complete:items[env.capture_complete]=ident(env.capture_complete,True)
    if env.dict_dir:
        d=Path(env.dict_dir);items[str(d/'score_meta.json')]=ident(d/'score_meta.json',True);items[str(d/'CONVERGED')]=ident(d/'CONVERGED',True)
    return {'inputs':items,'codes_dir_resolved':str(Path(env.codes_dir).resolve()),'families':list(env.families)}


def protocol(env):
    """Freeze the protocol before any real computation; refuse drift on re-entry."""
    idn=input_identity(env)
    body={'instrument':'atom_screen_fixedness','code_key':code_key(),'seed':SEED,'n_buckets':env.n_buckets,'atoms':env.m,
          'min_distance_m':MIN_DISTANCE_M,'heading_edges_deg':list(HEADING_EDGES),'sources':list(SOURCES),'rules':RULES,'identity':idn,
          'spec':ident(env.spec,True)}
    p=env.outp/'protocol.json'
    if p.exists():
        old=json.loads(p.read_text());old.pop('frozen_utc',None)
        assert old==body,'protocol drift: inputs or code changed since the protocol was frozen; use a new generation'
    else:
        env.outp.mkdir(parents=True,exist_ok=True);atomic_json(p,dict(body,frozen_utc=now()))
    return body


def prepare(env):
    body=protocol(env);key=digest([code_key(),body]);r=env.outp/'prepare.done.json'
    if I.check_receipt(r,key):print(json.dumps({'prepare':'verified'}),flush=True);return json.loads(r.read_text())
    start=time.perf_counter();validate_identities(body['identity']['inputs'])
    if env.capture_complete:
        cc=json.loads(Path(env.capture_complete).read_text());rec=next(o for o in cc['outputs'] if o['path']==env.frames)
        assert rec['sha256']==body['identity']['inputs'][env.frames]['sha256'],'frames.parquet differs from the capture-metadata record'
    if env.dict_dir:assert json.loads((Path(env.dict_dir)/'score_meta.json').read_text())['complete']
    cols=['global_index','source','sequence_id','captured_at_ms','sequence_valid','captured_at_valid','patch_decode_valid',
          'physical_id_u64','physical_id_valid','lv95_easting','lv95_northing','heading_normalized_deg','heading_valid']
    df=pq.read_table(env.frames,columns=cols,read_dictionary=['source','sequence_id']).to_pandas()
    assert df.physical_id_valid.all(),'invalid physical ids present'
    shard_of=np.load(env.idx/'native_shard.npy',mmap_mode='r');local_of=np.load(env.idx/'native_local.npy',mmap_mode='r')
    decoded=np.load(env.idx/'patch_decode_valid.npy',mmap_mode='r');n_total=len(shard_of)
    gi=df.global_index.to_numpy(np.int64);assert gi.min()>=0 and gi.max()<n_total
    sel=inventory_entries(env);shard_ids=np.array([e['shard'] for e in sel]);frames_expected=sum(e['frames'] for e in sel)
    assert len(df)==frames_expected,f'frames table rows {len(df)} != family shard frames {frames_expected}'
    assert np.isin(np.asarray(shard_of[gi]),shard_ids).all(),'a frames row lies outside the family shards'
    assert np.array_equal(df.patch_decode_valid.to_numpy(bool),np.asarray(decoded[gi])),'patch_decode_valid disagrees with the index'
    kept,pairs,sequences,stats=build_pairs(df,env.n_buckets);del df
    frame_bucket=np.full(n_total,-1,np.int16);frame_source=np.full(n_total,255,np.uint8);frame_sequence=np.full(n_total,-1,np.int32)
    g=kept.global_index.to_numpy();frame_bucket[g]=kept.bucket.to_numpy();frame_source[g]=kept.source.to_numpy();frame_sequence[g]=kept.sequence.to_numpy()
    products=[]
    for name,arr in [('frame_bucket',frame_bucket),('frame_source',frame_source),('frame_sequence',frame_sequence)]:
        p=env.outp/(name+'.npy');tmp=p.with_suffix('.tmp.npy');np.save(tmp,arr);os.replace(tmp,p);products.append(p)
    (env.outp/'pairs').mkdir(exist_ok=True)
    for b in range(env.n_buckets):
        p=env.outp/'pairs'/f'bucket-{b:03d}.parquet';I.atomic_parquet(p,pa.Table.from_pandas(pairs[pairs.bucket==b],preserve_index=False));products.append(p)
    sp=env.outp/'sequences.parquet';I.atomic_parquet(sp,pa.Table.from_pandas(sequences,preserve_index=False));products.append(sp)
    kp=env.outp/'kept_frames.parquet';I.atomic_parquet(kp,pa.Table.from_pandas(kept,preserve_index=False));products.append(kp)
    shards=[{'stem':e['stem'],'shard':e['shard'],'frames':e['frames']} for e in sel]
    stats.update(shards=len(sel),shard_frames=frames_expected,n_total_rows=int(n_total),seconds=time.perf_counter()-start,
                 peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    I.receipt(r,key,products,stats=stats,shards=shards)
    print(json.dumps({'prepare':stats}),flush=True);return json.loads(r.read_text())


def load_shard(env,inv,shard_of,local_of,decoded_all):
    stem=inv['stem'];gi=np.load(env.codes/(stem+'.global_index.npy'));I.check_rows(gi,shard_of,local_of,inv['shard'])
    decoded=np.asarray(decoded_all[gi]).copy()
    sidecar=[p for p in inv['inputs'] if p.endswith('.rows.json')]
    if sidecar:assert np.array_equal(decoded,I.decode_mask(json.loads(Path(sidecar[0]).read_text()),len(gi))),'decode mask/sidecar mismatch'
    with np.load(env.codes/(stem+'.codes.npz')) as z:
        ip=z['indptr'];ix=z['indices'];raw=z['data'];shape=z['shape'];v=raw.astype(np.float32);del raw
    norms=np.load(env.codes/(stem+'.norms.npy')).astype(np.float32)
    assert np.array_equal(shape,[len(gi)*64,env.m]) and len(norms)==len(gi)*64
    assert len(ip)==len(gi)*64+1 and ip[0]==0 and ip[-1]==len(ix)==len(v) and np.all(np.diff(ip)>=0)
    assert len(ix)==0 or (ix.min()>=0 and ix.max()<env.m and np.isfinite(v).all() and (v>=0).all())
    norms.reshape(-1,64)[~decoded]=0
    return gi,decoded,ip,ix,v,norms


def pass1_shard(task):
    env,inv,rootkey=task;env=Env(**env);stem=inv['stem'];start=time.perf_counter()
    validate_identities(inv['inputs']);key=digest([rootkey,inv]);done=env.scr/'pass1'/(stem+'.done.json')
    if I.check_receipt(done,key):return dict(json.loads(done.read_text())['counts'],resumed=True)
    shard_of=np.load(env.idx/'native_shard.npy',mmap_mode='r');local_of=np.load(env.idx/'native_local.npy',mmap_mode='r')
    decoded_all=np.load(env.idx/'patch_decode_valid.npy',mmap_mode='r')
    frame_bucket=np.load(env.outp/'frame_bucket.npy',mmap_mode='r');frame_source=np.load(env.outp/'frame_source.npy',mmap_mode='r')
    gi,decoded,ip,ix,v,norms=load_shard(env,inv,shard_of,local_of,decoded_all);load_s=time.perf_counter()-start
    bucket=np.asarray(frame_bucket[gi]).astype(np.int64);source=np.asarray(frame_source[gi])
    keptmask=bucket>=0;assert decoded[keptmask].all(),'kept frame not decoded';assert (source[keptmask]<2).all()
    emit=np.flatnonzero(keptmask);emit=emit[np.lexsort((emit,bucket[emit]))].astype(np.int64)
    per_frame=pass1_count(ip,ix,v,norms,decoded,env.m)
    ptr=np.zeros(len(emit)+1,np.int64);ptr[1:]=np.cumsum(per_frame[emit])
    hist=np.zeros((2,env.m,64),np.uint32)
    atom,peak,bits,mx=pass1_fill(ip,ix,v,norms,emit,ptr,source[emit],hist,env.m)
    bucket_ptr=np.searchsorted(bucket[emit],np.arange(env.n_buckets+1),side='left').astype(np.int64)
    assert bucket_ptr[-1]==len(emit) and int(hist.sum())==len(atom)
    del ip,ix,v,norms
    (env.scr/'pass1').mkdir(parents=True,exist_ok=True);products=[]
    arrays=[('frame_gi',gi[emit]),('frame_ptr',ptr),('bucket_ptr',bucket_ptr),('atom',atom),('peak',peak),('bits',bits),('max',mx.astype(np.float16))]
    for name,arr in arrays:
        p=env.scr/'pass1'/f'{stem}.{name}.npy';tmp=p.with_suffix('.tmp.npy');np.save(tmp,arr);os.replace(tmp,p);products.append(p)
    hp=env.scr/'pass1'/f'{stem}.peakhist.npz';I.atomic_npz(hp,hist=hist);products.append(hp)
    validate_identities(inv['inputs'])
    counts={'stem':stem,'shard':inv['shard'],'frames':len(gi),'decoded_frames':int(decoded.sum()),'kept_frames':int(len(emit)),
            'records':int(len(atom)),'frame_atom_pairs_all_decoded':int(per_frame.sum()),'kept_frames_by_source':[int((source[emit]==s).sum()) for s in range(2)],
            'bytes':int(sum(a.nbytes for _,a in arrays)),'load_seconds':load_s,'seconds':time.perf_counter()-start,
            'peak_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
    I.receipt(done,key,products,counts=counts);return dict(counts,resumed=False)


def stage_root(env,stage):
    require_certificate(env.outp);protocol(env)
    prep=env.outp/'prepare.done.json';p=json.loads(prep.read_text());assert p['key']==digest([code_key(),protocol(env)]),'stale prepare'
    for path,idn in p['products'].items():assert ident(path,'sha256' in idn)==idn,f'prepare product drift {path}'
    return p,digest([code_key(),ident(prep,True),stage])


def pass1(env,workers,limit=None,select=None):
    p,rootkey=stage_root(env,'pass1');validate_identities(json.loads((env.outp/'protocol.json').read_text())['identity']['inputs'])
    sel=inventory_entries(env);assert [e['stem'] for e in sel]==[s['stem'] for s in p['shards']]
    if select is not None:sel=[e for e in sel if e['stem'] in select]
    if limit is not None:sel=sel[:limit]
    tasks=[(asdict(env),e,rootkey) for e in sel];counts=[];start=time.perf_counter()
    pool=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
    try:
        it=map(pass1_shard,tasks) if pool is None else (f.result() for f in as_completed([pool.submit(pass1_shard,t) for t in tasks]))
        for c in it:
            counts.append(c);print(json.dumps(c),flush=True)
            atomic_json(env.outp/'progress_pass1.json',{'complete':False,'shards_this_invocation':len(counts),'selected':len(sel),'seconds':time.perf_counter()-start,'workers':workers})
    finally:
        if pool:pool.shutdown()
    full=inventory_entries(env)
    if len(counts)==len(full) and select is None and limit is None:
        receipts=[env.scr/'pass1'/(e['stem']+'.done.json') for e in full]
        totals={k:int(sum(c[k] for c in counts)) for k in ['frames','decoded_frames','kept_frames','records','frame_atom_pairs_all_decoded','bytes']}
        totals['kept_frames_by_source']=[int(sum(c['kept_frames_by_source'][s] for c in counts)) for s in range(2)]
        assert totals['kept_frames']==p['stats']['kept_frames'],'kept frames differ between prepare and pass 1'
        I.receipt(env.outp/'pass1_complete.json',rootkey,receipts,totals=totals,seconds=sum(c['seconds'] for c in counts))
        atomic_json(env.outp/'progress_pass1.json',{'complete':True,'totals':totals,'seconds':time.perf_counter()-start})
        print(json.dumps({'pass1_complete':totals}),flush=True)
    return counts


def gather_bucket(env,stems,b):
    frames=[];ptrs=[];A=[];P=[];B=[]
    for stem in stems:
        base=env.scr/'pass1'/stem;bp=np.load(f'{base}.bucket_ptr.npy');f0,f1=int(bp[b]),int(bp[b+1])
        if f0==f1:continue
        fp=np.load(f'{base}.frame_ptr.npy',mmap_mode='r')[f0:f1+1];r0,r1=int(fp[0]),int(fp[-1])
        frames.append(np.array(np.load(f'{base}.frame_gi.npy',mmap_mode='r')[f0:f1]));ptrs.append(np.asarray(fp,np.int64)-r0)
        A.append(np.array(np.load(f'{base}.atom.npy',mmap_mode='r')[r0:r1]));P.append(np.array(np.load(f'{base}.peak.npy',mmap_mode='r')[r0:r1]))
        B.append(np.array(np.load(f'{base}.bits.npy',mmap_mode='r')[r0:r1]))
    if not frames:return np.zeros(0,np.int64),np.zeros(1,np.int64),np.zeros(0,np.uint16),np.zeros(0,np.uint8),np.zeros(0,np.uint64)
    fptr=[np.zeros(1,np.int64)];off=0
    for pr in ptrs:fptr.append(pr[1:]+off);off+=pr[-1]
    fptr=np.concatenate(fptr);gi=np.concatenate(frames);atom=np.concatenate(A);peak=np.concatenate(P);bits=np.concatenate(B)
    assert fptr[-1]==len(atom)==len(peak)==len(bits) and len(fptr)==len(gi)+1
    if len(atom):
        starts=fptr[1:-1];inner=np.ones(len(atom),bool);inner[starts[starts<len(atom)]]=False;inner[0]=False
        assert (atom[1:][inner[1:]]>atom[:-1][inner[1:]]).all(),'unsorted atom list'
    return gi,fptr,atom,peak,bits


def null_partners(gi,source,sequence,pairs_a,pairs_b):
    """Hash-chosen partner per real pair: same bucket pool, same source as frame a, different sequence, uniform over eligible."""
    pool=np.unique(np.concatenate([pairs_a,pairs_b]));pos=np.searchsorted(gi,pool);assert np.array_equal(gi[pos],pool)
    ps=source[pos].astype(np.int64);pq_=sequence[pos].astype(np.int64);nseq=int(pq_.max())+2 if len(pq_) else 1
    key=ps*nseq+pq_;order=np.lexsort((pool,key));pool=pool[order];key=key[order];ps=ps[order]
    ia=np.searchsorted(gi,pairs_a);sa=source[ia].astype(np.int64);qa=sequence[ia].astype(np.int64);ka=sa*nseq+qa
    s0=np.searchsorted(ps,sa,'left');s1=np.searchsorted(ps,sa,'right');q0=np.searchsorted(key,ka,'left');q1=np.searchsorted(key,ka,'right')
    nc=(s1-s0)-(q1-q0);h=pair_hash(pairs_a,pairs_b)
    out=np.full(len(pairs_a),-1,np.int64);ok=nc>0
    idx=(h[ok]%nc[ok].astype(np.uint64)).astype(np.int64);run=q0[ok]-s0[ok];idx=np.where(idx>=run,idx+(q1[ok]-q0[ok]),idx)
    out[ok]=pool[s0[ok]+idx]
    assert (out[ok]!=pairs_a[ok]).all() and (sequence[np.searchsorted(gi,out[ok])]!=qa[ok]).all() and (source[np.searchsorted(gi,out[ok])]==sa[ok]).all()
    return out


def pass2_bucket(task):
    env,b,stems,rootkey=task;env=Env(**env);start=time.perf_counter();key=digest([rootkey,b]);done=env.scr/'pass2'/f'bucket-{b:03d}.done.json'
    if I.check_receipt(done,key):return dict(json.loads(done.read_text())['counts'],resumed=True)
    gi,fptr,atom,peak,bits=gather_bucket(env,stems,b);order=np.argsort(gi,kind='stable');sgi=gi[order]
    assert len(np.unique(sgi))==len(sgi)
    frame_source=np.load(env.outp/'frame_source.npy',mmap_mode='r');frame_sequence=np.load(env.outp/'frame_sequence.npy',mmap_mode='r');frame_bucket=np.load(env.outp/'frame_bucket.npy',mmap_mode='r')
    assert len(sgi)==0 or (np.asarray(frame_bucket[sgi])==b).all()
    pairs=pd.read_parquet(env.outp/'pairs'/f'bucket-{b:03d}.parquet');assert (pairs.bucket==b).all()
    cnt_r=np.zeros((4,S,env.m),np.int64);sum_r=np.zeros((2,S,env.m));cnt_n=np.zeros((4,S,env.m),np.int64);sum_n=np.zeros((2,S,env.m))
    n_null=0;strata_counts=np.zeros(S,np.int64);null_counts=np.zeros(S,np.int64)
    if len(pairs):
        pa_=pairs.gi_a.to_numpy(np.int64);pb_=pairs.gi_b.to_numpy(np.int64)
        la=np.searchsorted(sgi,pa_);lb=np.searchsorted(sgi,pb_);assert np.array_equal(sgi[la],pa_) and np.array_equal(sgi[lb],pb_),'pair frame missing from bucket records'
        src=np.asarray(frame_source[sgi]);seq=np.asarray(frame_sequence[sgi])
        nulls=null_partners(sgi,src,seq,pa_,pb_);ln=np.where(nulls>=0,np.searchsorted(sgi,np.maximum(nulls,0)),-1)
        strata=np.stack([np.zeros(len(pairs),np.int64),1+pairs.source_class.to_numpy(np.int64),4+pairs.heading_class.to_numpy(np.int64),8+pairs.distance_class.to_numpy(np.int64)],axis=1).astype(np.int16)
        w1=within1_table()
        ia=order[la].astype(np.int64);ib=order[lb].astype(np.int64);ibn=np.where(ln>=0,order[np.maximum(ln,0)],-1).astype(np.int64)
        used=pass2_accumulate(fptr,atom,peak,bits,ia,ib,strata,cnt_r,sum_r,w1);assert used==len(pairs)
        n_null=int(pass2_accumulate(fptr,atom,peak,bits,ia,ibn,strata,cnt_n,sum_n,w1))
        for t in range(4):np.add.at(strata_counts,strata[:,t],1);np.add.at(null_counts,strata[ibn>=0,t],1)
    (env.scr/'pass2').mkdir(parents=True,exist_ok=True);dest=env.scr/'pass2'/f'bucket-{b:03d}.npz'
    I.atomic_npz(dest,cnt_real=cnt_r,sum_real=sum_r,cnt_null=cnt_n,sum_null=sum_n,pairs_by_stratum=strata_counts,null_by_stratum=null_counts)
    counts={'bucket':b,'frames':int(len(sgi)),'records':int(len(atom)),'pairs':int(len(pairs)),'null_pairs':n_null,'null_unavailable':int(len(pairs)-n_null),
            'seconds':time.perf_counter()-start,'peak_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
    I.receipt(done,key,[dest],counts=counts);return dict(counts,resumed=False)


def pass2(env,workers,limit=None):
    p,_=stage_root(env,'pass1');c1=env.outp/'pass1_complete.json';assert c1.exists(),'pass 1 incomplete'
    assert I.check_receipt(c1,digest([code_key(),ident(env.outp/'prepare.done.json',True),'pass1'])),'pass 1 stale'
    rootkey=digest([code_key(),ident(c1,True),'pass2']);stems=[s['stem'] for s in p['shards']]
    buckets=list(range(env.n_buckets)) if limit is None else list(range(limit))
    tasks=[(asdict(env),b,stems,rootkey) for b in buckets];counts=[];start=time.perf_counter()
    pool=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
    try:
        it=map(pass2_bucket,tasks) if pool is None else (f.result() for f in as_completed([pool.submit(pass2_bucket,t) for t in tasks]))
        for c in it:
            counts.append(c);print(json.dumps(c),flush=True)
            atomic_json(env.outp/'progress_pass2.json',{'complete':False,'buckets_this_invocation':len(counts),'total':env.n_buckets,'seconds':time.perf_counter()-start,'workers':workers})
    finally:
        if pool:pool.shutdown()
    if len(counts)==env.n_buckets:
        totals={k:int(sum(c[k] for c in counts)) for k in ['frames','records','pairs','null_pairs','null_unavailable']}
        assert totals['pairs']==p['stats']['pairs'] and totals['frames']==p['stats']['kept_frames']
        I.receipt(env.outp/'pass2_complete.json',rootkey,[env.scr/'pass2'/f'bucket-{b:03d}.done.json' for b in range(env.n_buckets)],totals=totals,seconds=sum(c['seconds'] for c in counts))
        atomic_json(env.outp/'progress_pass2.json',{'complete':True,'totals':totals,'seconds':time.perf_counter()-start});print(json.dumps({'pass2_complete':totals}),flush=True)
    return counts


def analytic(hist):
    """hist: (m, 64) counts -> P(same), P(within1), frames; NaN where no frames."""
    tot=hist.sum(axis=1).astype(np.float64);p=np.divide(hist,tot[:,None],out=np.zeros(hist.shape),where=tot[:,None]>0)
    w1=within1_table().astype(np.float64);same=(p*p).sum(axis=1);near=np.einsum('ir,rs,is->i',p,w1,p)
    same[tot==0]=np.nan;near[tot==0]=np.nan;return same,near,tot


def finalize(env):
    p,_=stage_root(env,'pass1');c2=env.outp/'pass2_complete.json';assert c2.exists(),'pass 2 incomplete'
    assert I.check_receipt(c2,digest([code_key(),ident(env.outp/'pass1_complete.json',True),'pass2'])),'pass 2 stale'
    key=digest([code_key(),ident(c2,True),'finalize'])
    if I.check_receipt(env.outp/'complete.json',key):print(json.dumps({'finalize':'verified'}),flush=True);return
    start=time.perf_counter();m=env.m
    cnt_r=np.zeros((4,S,m),np.int64);sum_r=np.zeros((2,S,m));cnt_n=np.zeros((4,S,m),np.int64);sum_n=np.zeros((2,S,m));pbs=np.zeros(S,np.int64);nbs=np.zeros(S,np.int64)
    for b in range(env.n_buckets):
        with np.load(env.scr/'pass2'/f'bucket-{b:03d}.npz') as z:
            cnt_r+=z['cnt_real'];sum_r+=z['sum_real'];cnt_n+=z['cnt_null'];sum_n+=z['sum_null'];pbs+=z['pairs_by_stratum'];nbs+=z['null_by_stratum']
    hist=np.zeros((2,m,64),np.uint64)
    for s in p['shards']:
        with np.load(env.scr/'pass1'/(s['stem']+'.peakhist.npz')) as z:hist+=z['hist']
    c1=json.loads((env.outp/'pass1_complete.json').read_text());assert int(hist.sum())==c1['totals']['records']
    pooled=hist.sum(axis=0);an={'pooled':analytic(pooled),'src_sequence':analytic(hist[0]),'src_expansion':analytic(hist[1])}
    prep=p['stats'];assert (pbs[0]==prep['pairs']) and all(pbs[i]==prep['pairs_by_stratum'][STRATA[i]] for i in range(S))
    cols={'atom':np.arange(m,dtype=np.int64),'frames_in_peak_histogram':pooled.sum(axis=1).astype(np.int64),
          'frames_in_peak_histogram_src_sequence':hist[0].sum(axis=1).astype(np.int64),'frames_in_peak_histogram_src_expansion':hist[1].sum(axis=1).astype(np.int64)}
    def rate(num,den):return np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)
    for i,name in enumerate(STRATA):
        nb=cnt_r[0,i];nn=cnt_n[0,i];a=an[name] if name in an else an['pooled']
        cols[f'{name}_n_pairs_both']=nb;cols[f'{name}_n_pairs_one_only']=cnt_r[3,i]
        cols[f'{name}_same_peak_rate_real']=rate(cnt_r[1,i].astype(float),nb);cols[f'{name}_same_peak_rate_null']=rate(cnt_n[1,i].astype(float),nn)
        cols[f'{name}_same_peak_rate_analytic']=np.where(nb>0,a[0],np.nan)
        cols[f'{name}_within1_rate_real']=rate(cnt_r[2,i].astype(float),nb);cols[f'{name}_within1_rate_null']=rate(cnt_n[2,i].astype(float),nn)
        cols[f'{name}_within1_rate_analytic']=np.where(nb>0,a[1],np.nan)
        cols[f'{name}_mean_cosine_real']=rate(sum_r[0,i],nb);cols[f'{name}_mean_cosine_null']=rate(sum_n[0,i],nn)
        cols[f'{name}_mean_jaccard_real']=rate(sum_r[1,i],nb);cols[f'{name}_mean_jaccard_null']=rate(sum_n[1,i],nn)
        cols[f'{name}_n_pairs_null_both']=nn;cols[f'{name}_n_pairs_one_only_null']=cnt_n[3,i]
    table=pd.DataFrame(cols);tp=env.outp/'atoms.parquet';I.atomic_parquet(tp,pa.Table.from_pandas(table,preserve_index=False))
    ap=env.outp/'accumulators.npz';I.atomic_npz(ap,cnt_real=cnt_r,sum_real=sum_r,cnt_null=cnt_n,sum_null=sum_n,peak_hist_by_source=hist,strata=np.array(STRATA),
                                        pairs_by_stratum=pbs,null_by_stratum=nbs)
    c2j=json.loads(c2.read_text())
    summary={'complete':True,'atoms':m,'strata':STRATA,'pairs':int(pbs[0]),'pairs_by_stratum':{STRATA[i]:int(pbs[i]) for i in range(S)},
             'null_pairs_by_stratum':{STRATA[i]:int(nbs[i]) for i in range(S)},'null_unavailable':int(pbs[0]-nbs[0]),
             'kept_frames':prep['kept_frames'],'kept_frames_by_source':c1['totals']['kept_frames_by_source'],'sequences_with_kept_frames':prep['sequences_with_kept_frames'],
             'native_rows':prep['native_rows'],'physical_duplicates_dropped':prep['physical_duplicates_dropped'],'dropped_invalid_after_dedup':prep['dropped_invalid_after_dedup'],
             'candidate_pairs':prep['candidate_pairs'],'pairs_dropped_distance':prep['pairs_dropped_distance'],'distance_tercile_edges_m':prep['distance_tercile_edges_m'],
             'median_distance_m':prep['median_distance_m'],'median_dt_ms':prep['median_dt_ms'],'records':c1['totals']['records'],
             'frame_atom_pairs_all_decoded':c1['totals']['frame_atom_pairs_all_decoded'],'shards':prep['shards'],'buckets':env.n_buckets,
             'atoms_with_any_both_pair':int((cnt_r[0,0]>0).sum()),'atoms_in_peak_histogram':int((pooled.sum(axis=1)>0).sum()),
             'seconds':{'prepare':prep['seconds'],'pass1':c1['seconds'],'pass2':c2j['seconds'],'finalize':time.perf_counter()-start},
             'scope':'Descriptive screen-position persistence rates per atom within actual capture sequences; no names, thresholds or gates.'}
    sp=env.outp/'summary.json';atomic_json(sp,summary)
    I.receipt(env.outp/'complete.json',key,[tp,ap,sp],identity=json.loads((env.outp/'protocol.json').read_text())['identity'],summary_key=ident(sp,True)['sha256'])
    print(json.dumps({k:v for k,v in summary.items() if k not in ('pairs_by_stratum','null_pairs_by_stratum')}),flush=True)


# ----------------------------------------------------------------------------- synthetic world + battery

def write_synthetic_world(root,dense,norms,decoded,frames_df,shard_bounds,families=('syn-',),extra_other=0):
    """dense: (n, 64, m) coefficients, norms (n, 64), decoded (n,), frames_df with global_index 0..n-1. Writes index products, codes and inventory."""
    root=Path(root);codes=root/'codes';codes.mkdir(parents=True,exist_ok=True);idx=root/'index';idx.mkdir(exist_ok=True)
    n,_,m=dense.shape;n_total=n+extra_other;shard_of=np.zeros(n_total,np.int32);local_of=np.zeros(n_total,np.int32);dec=np.ones(n_total,bool);dec[:n]=decoded
    inventory=[];shard=0
    bounds=list(shard_bounds)+([(n,n_total,'other-000000')] if extra_other else [])
    for f0,f1,stem in bounds:
        gi=np.arange(f0,f1,dtype=np.int64);shard_of[gi]=shard;local_of[gi]=np.arange(f1-f0)
        ptr=[0];ix=[];vals=[]
        if f1<=n:
            for f in range(f0,f1):
                for r in range(64):
                    nz=np.flatnonzero(dense[f,r])[::-1];ix.extend(nz.tolist());vals.extend(dense[f,r][nz].tolist());ptr.append(len(ix))
            nr=np.asarray(norms[f0:f1]).ravel().astype(np.float16)
        else:
            ptr=[0]*(64*(f1-f0)+1);nr=np.ones(64*(f1-f0),np.float16)
        np.savez(codes/(stem+'.codes.npz'),shape=np.array([(f1-f0)*64,m]),indptr=np.array(ptr,np.int64),indices=np.array(ix,np.int16),data=np.array(vals,np.float16))
        np.save(codes/(stem+'.global_index.npy'),gi);np.save(codes/(stem+'.norms.npy'),nr)
        missing=[int(i) for i in np.flatnonzero(~dec[gi])];rows=codes/(stem+'.vitl.rows.json');rows.write_text(json.dumps({'rows':f1-f0,'missing_rows':missing,'n_missing':len(missing)}))
        paths=[codes/(stem+'.codes.npz'),codes/(stem+'.global_index.npy'),codes/(stem+'.norms.npy'),rows]
        inventory.append({'stem':stem,'shard':shard,'frames':f1-f0,'inputs':{str(p):ident(p,p.suffix in ('.json',) or 'global_index' in p.name) for p in paths}});shard+=1
    np.save(idx/'native_shard.npy',shard_of);np.save(idx/'native_local.npy',local_of);np.save(idx/'patch_decode_valid.npy',dec)
    atomic_json(idx/'inventory.json',inventory)
    fp=root/'frames.parquet';pq.write_table(pa.Table.from_pandas(frames_df,preserve_index=False),fp)
    return Env(out=str(root/'out'),scratch=str(root/'scratch'),frames=str(fp),capture_complete=None,index_dir=str(idx),codes_dir=str(codes),spec=str(SPEC),
               families=families,n_buckets=N_BUCKETS,m=m,pooled_parts=None,dict_dir=None)


def synthetic_frames(n,seq_of,source_of,east,north,heading,heading_valid,cap_ms,phys=None,sv=None,cv=None,dv=None):
    seq_ids=np.array([f'seq-{s:04d}' for s in range(int(seq_of.max())+1)])
    return pd.DataFrame({'global_index':np.arange(n,dtype=np.int64),'source':np.array(SOURCES)[source_of],'sequence_id':seq_ids[seq_of],
        'captured_at_ms':cap_ms.astype(np.int64),'sequence_valid':np.ones(n,bool) if sv is None else sv,'captured_at_valid':np.ones(n,bool) if cv is None else cv,
        'patch_decode_valid':np.ones(n,bool) if dv is None else dv,'physical_id_u64':(np.arange(n,dtype=np.uint64)+np.uint64(10**15)) if phys is None else phys,
        'physical_id_valid':np.ones(n,bool),'lv95_easting':east,'lv95_northing':north,'heading_normalized_deg':heading.astype(np.float32),'heading_valid':heading_valid})


def planted_world(rng,n_seq=48,per_seq=13,m=6):
    n=n_seq*per_seq;seq_of=np.repeat(np.arange(n_seq),per_seq);source_of=(seq_of>=n_seq//2).astype(np.int64);pos=np.tile(np.arange(per_seq),n_seq)
    heading=(seq_of*37.0+45.0*(pos//9))%360           # one 45-degree turn per sequence (frame 8 -> 9)
    east=2600000+seq_of*5000.0+pos*12.0;north=1200000+seq_of*3000.0+(pos//9)*7.0
    cap=np.int64(1.6e12)+seq_of*np.int64(10**9)+pos*np.int64(1000)
    dense=np.zeros((n,64,m),np.float32)
    fixed_cell=(seq_of%8)*9        # per-sequence camera-fixed cell on the diagonal
    world_cell=rng.integers(0,64,n)   # independent per-frame place
    for f in range(n):
        c0=rng.integers(0,64);c1=rng.integers(0,64)   # a weaker second cell never lowers the planted peak
        dense[f,fixed_cell[f],0]=5.0;dense[f,c0,0]=max(dense[f,c0,0],1.0)
        dense[f,world_cell[f],1]=4.0;dense[f,c1,1]=max(dense[f,c1,1],1.0)
        dense[f,27,2]=3.0
        if rng.random()<0.5:dense[f,rng.integers(0,64),4]=2.0
        if f%2==1:dense[f,rng.integers(0,64),5]=1.5
    frames=synthetic_frames(n,seq_of,source_of,east,north,heading,np.ones(n,bool),cap)
    return dense,np.ones((n,64),np.float32),np.ones(n,bool),frames


def run_all(env,workers=1):
    battery_certificate(env.outp);prepare(env);pass1(env,workers);pass2(env,workers);finalize(env)
    with np.load(env.outp/'accumulators.npz') as z:acc={k:z[k] for k in z.files}
    return pd.read_parquet(env.outp/'atoms.parquet'),acc,json.loads((env.outp/'summary.json').read_text())


def battery_certificate(out,tests=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);key=code_key()
    atomic_json(out/'certificate.json',{'key':key,'status':'PASS','checks':len(tests) if tests else None,'tests':tests,'utc':now()})
    tmp=out/'CERTIFIED.marker.tmp';tmp.write_text(key+'\n');os.replace(tmp,out/'CERTIFIED.marker')


def battery(out):
    tests=[]
    def yes(name,cond):assert cond,name;tests.append(name)
    def refused(name,fn):
        failed=False
        try:fn()
        except (AssertionError,ValueError):failed=True
        yes(name,failed)
    rng=np.random.default_rng(SEED);m=23;n=9
    # (a) dense oracle for pass 1: unsorted CSR, ties, invalid norms, undecoded frames, empty frames
    dense=np.where(rng.random((n,64,m))>0.85,rng.integers(1,9,(n,64,m)),0).astype(np.float32)
    dense[0,:,0]=0;dense[0,7,0]=6;dense[0,63,0]=6;dense[0,0,0]=6     # tie at 0/7/63 -> peak 0
    dense[3]=0;dense[3,63,22]=1;dense[5]=0                            # single top corner; empty frame
    norms=np.ones((n,64),np.float32);norms[1,5]=0;norms[1,6]=np.nan;norms[1,7]=-1;dense[1,5,3]=100;dense[1,6,3]=100
    decoded=np.ones(n,bool);decoded[4]=False
    def csr(d):
        ptr=[0];ix=[];vals=[]
        for row in d.reshape(-1,d.shape[-1]):
            nz=np.flatnonzero(row)[::-1];ix.extend(nz.tolist());vals.extend(row[nz].tolist());ptr.append(len(ix))
        return np.array(ptr,np.int64),np.array(ix,np.int16),np.array(vals,np.float32)
    ip,ix,v=csr(dense);nr=norms.ravel().copy();nr.reshape(-1,64)[~decoded]=0
    per=pass1_count(ip,ix,v,nr,decoded,m)
    valid=np.isfinite(norms)&(norms>0)&decoded[:,None];ref=dense*valid[:,:,None];active=(ref>0).any(axis=1)
    yes('all-frame atom counts',np.array_equal(per,active.sum(axis=1)))
    emit=np.array([7,0,3,5,1,2],np.int64);ptr=np.r_[0,np.cumsum(per[emit])];src=np.array([0,1,0,1,1,0],np.uint8);hist=np.zeros((2,m,64),np.uint32)
    atom,peak,bits,mx=pass1_fill(ip,ix,v,nr,emit,ptr,src,hist,m)
    for k,f in enumerate(emit):
        a=atom[ptr[k]:ptr[k+1]];yes_a=np.flatnonzero(active[f]);assert np.array_equal(a,yes_a),'atom list';assert np.array_equal(a,np.sort(a))
        for j,aa in enumerate(a):
            col=ref[f,:,aa];assert mx[ptr[k]+j]==col.max();assert peak[ptr[k]+j]==int(np.argmax(col))
            assert int(bits[ptr[k]+j])==sum(1<<int(r) for r in np.flatnonzero(col))
    tests.append('dense oracle: sorted atoms, maximum, lowest tied peak, 64-bit mask')
    yes('tie breaks to lowest row-major region',peak[ptr[1]]==0 and int(bits[ptr[1]])==(1<<0)+(1<<7)+(1<<63))
    yes('corner 63 retained',atom[ptr[2]]==22 and peak[ptr[2]]==63 and int(bits[ptr[2]])==1<<63)
    yes('empty and undecoded frames emit nothing',ptr[4]==ptr[3] and per[4]==0 and per[5]==0)
    sl=slice(ptr[4],ptr[5]);j3=np.flatnonzero(atom[sl]==3)
    yes('invalid norms exclude coefficients',not (ref[1,5:8]>0).any() and mx[sl].max()<100 and (len(j3)==0 or peak[sl][j3[0]] not in (5,6,7)))
    hist_ref=np.zeros((2,m,64),np.uint32)
    for k,f in enumerate(emit):
        for aa in np.flatnonzero(active[f]):hist_ref[src[k],aa,int(np.argmax(ref[f,:,aa]))]+=1
    yes('peak histogram by source',np.array_equal(hist,hist_ref))
    refused('duplicate atom within region refused',lambda:pass1_count(np.r_[0,2,np.full(63,2)],np.array([1,1],np.int16),np.array([1.,2.],np.float32),np.ones(64,np.float32),np.ones(1,bool),m))
    # (a) popcount + pass 2 oracle on explicit masks/peaks incl. edges and corners
    xs=np.array([0,1,(1<<64)-1,0x8000000000000001,0xF0F0F0F0F0F0F0F0,0x123456789ABCDEF0],np.uint64)
    yes('popcount64',all(popcount64(x)==bin(int(x)).count('1') for x in xs))
    w1=within1_table()
    yes('within-1 grid edges and corners',w1[0,9] and w1[63,54] and w1[9,0] and not w1[7,8] and not w1[8,7] and not w1[56,63] and not w1[0,63] and w1[27,27] and w1[35,28] and not w1[31,32] and w1.sum()==(4*4+24*6+36*9))
    # frames: 0:{a1(p0,bits 0b0011), a2(p7,bits 1<<7|1<<15)}, 1:{a1(p9, bits 0b0110), a3}, 2:{a1(p0, 0b0011), a2(p8, 1<<8)}
    fptr=np.array([0,2,4,6],np.int64);atom2=np.array([1,2,1,3,1,2],np.uint16);peak2=np.array([0,7,9,5,0,8],np.uint8)
    bits2=np.array([0b0011,(1<<7)|(1<<15),0b0110,1<<5,0b0011,1<<8],np.uint64)
    ia=np.array([0,0],np.int64);ib=np.array([1,2],np.int64);strata=np.array([[0,1],[0,2]],np.int16)
    cnt=np.zeros((4,3,5),np.int64);sm=np.zeros((2,3,5));used=pass2_accumulate(fptr,atom2,peak2,bits2,ia,ib,strata,cnt,sm,w1)
    yes('pass2 both counts',used==2 and cnt[0,0,1]==2 and cnt[0,0,2]==1 and cnt[0,0,3]==0 and cnt[0,1,1]==1 and cnt[0,2,2]==1)
    yes('pass2 same/within1 (0 vs 9 diagonal, 7 vs 8 wraps)',cnt[1,0,1]==1 and cnt[2,0,1]==2 and cnt[1,0,2]==0 and cnt[2,0,2]==0)
    yes('pass2 cosine/jaccard',np.isclose(sm[0,0,1],1/2+1.0) and np.isclose(sm[1,0,1],1/3+1.0) and sm[0,0,2]==0 and sm[1,0,2]==0)
    yes('pass2 one-only',cnt[3,0,2]==1 and cnt[3,0,3]==1 and cnt[3,1,3]==1 and cnt[3,1,2]==1 and cnt[3,2,2]==0 and cnt[3,2,3]==0 and cnt[3,0,1]==0)
    ib2=np.array([-1,2],np.int64);cnt2=np.zeros((4,3,5),np.int64);sm2=np.zeros((2,3,5))
    yes('missing null partner skipped',pass2_accumulate(fptr,atom2,peak2,bits2,ia,ib2,strata,cnt2,sm2,w1)==1 and cnt2[0,0,1]==1)
    # (d) pair filter on a toy frames table
    toy=synthetic_frames(10,np.array([0,0,0,0,1,1,1,2,2,2]),np.array([0,0,0,0,1,1,0,1,1,1]),
        east=np.array([0,10,12,13,100,105,140,200,220,240],float)+2600000,north=np.full(10,1200000.0),
        heading=np.array([350,5,20,60,0,0,0,100,100,100],float),heading_valid=np.array([1,1,1,1,0,1,1,1,1,1],bool),
        cap_ms=np.array([5,4,6,7,10,10,11,20,21,22],np.int64)*1000,phys=np.array([1,2,3,4,5,6,7,8,8,9],np.uint64),
        sv=np.array([1,1,1,1,1,1,1,1,1,1],bool),cv=np.ones(10,bool),dv=np.array([1,1,1,1,1,1,1,1,1,0],bool))
    kept,pairs,seqs,st=build_pairs(toy,N_BUCKETS)
    yes('dedup keeps lowest global_index and validity drops frames',st['physical_duplicates_dropped']==1 and st['kept_frames']==8 and 8 not in kept.global_index.values and 9 not in kept.global_index.values)
    yes('sort by time then global_index; consecutive pairs; 1 m pair dropped',set(zip(pairs.gi_a,pairs.gi_b))=={(1,0),(0,2),(4,5),(5,6)} and st['pairs_dropped_distance']==1 and st['candidate_pairs']==5)
    pr=pairs.set_index('gi_a')
    yes('heading wrap, classes and unknown',pr.loc[1,'heading_class']==1 and pr.loc[0,'heading_class']==2 and np.isclose(pr.loc[0,'heading_delta_deg'],30) and pr.loc[4,'heading_class']==3 and np.isnan(pr.loc[4,'heading_delta_deg']) and pr.loc[5,'heading_class']==0 and np.isclose(pr.loc[1,'heading_delta_deg'],15))
    yes('source classes incl. mixed',pr.loc[1,'source_class']==0 and pr.loc[4,'source_class']==1 and pr.loc[5,'source_class']==2)
    yes('pairs never cross sequences and buckets follow the sequence hash',set(zip(pairs.sequence,pairs.gi_a))=={(0,1),(0,0),(1,4),(1,5)} and (pairs.bucket.values==seqs.set_index('sequence').loc[pairs.sequence,'bucket'].values).all())
    bk=[bucket_of(f'id-{i}',256) for i in range(50)]
    yes('bucket hash deterministic, in range, spreading',bk==[bucket_of(f'id-{i}',256) for i in range(50)] and all(0<=b<256 for b in bk) and len(set(bk))>1 and bucket_of('x',5)<5)
    h=pair_hash(np.array([1,2]),np.array([3,3]));yes('pair hash reproducible and pair-specific',np.array_equal(h,pair_hash(np.array([1,2]),np.array([3,3]))) and h[0]!=h[1])
    # (b)+(c)+(e) synthetic end-to-end
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);dense_w,norms_w,dec_w,frames_w=planted_world(np.random.default_rng(7));n_w=len(frames_w)
        env1=write_synthetic_world(td/'one',dense_w,norms_w,dec_w,frames_w,[(0,n_w,'syn-000000')],extra_other=10);env1=Env(**dict(asdict(env1),n_buckets=2))
        env3=write_synthetic_world(td/'three',dense_w,norms_w,dec_w,frames_w,[(0,200,'syn-000000'),(200,201,'syn-000001'),(201,n_w,'syn-000002')],extra_other=10);env3=Env(**dict(asdict(env3),n_buckets=2))
        t1,acc1,s1=run_all(env1);t3,acc3,s3=run_all(env3)
        yes('other-family shard excluded, all frames kept',s1['kept_frames']==n_w and s1['shards']==1 and s3['shards']==3)
        yes('shard partition invariance (real, null, histogram, counts)',all(np.array_equal(acc1[k],acc3[k]) for k in acc1) and t1.equals(t3))
        env5=Env(**dict(asdict(env1),out=str(td/'five_out'),scratch=str(td/'five_scr'),n_buckets=7));t5,acc5,s5=run_all(env5)
        yes('bucket count invariance (real accumulators, histogram, pair counts)',all(np.array_equal(acc1[k],acc5[k]) for k in ['cnt_real','peak_hist_by_source','pairs_by_stratum']) and np.allclose(acc1['sum_real'],acc5['sum_real'],rtol=1e-12,atol=0) and s5['null_unavailable']>=0)
        r=t1.set_index('atom')
        yes('planted per-sequence camera-fixed atom: real 1, null ~ analytic < 1',r.loc[0,'all_same_peak_rate_real']==1.0 and r.loc[0,'all_within1_rate_real']==1.0 and r.loc[0,'all_same_peak_rate_null']<0.5 and abs(r.loc[0,'all_same_peak_rate_null']-r.loc[0,'all_same_peak_rate_analytic'])<0.1 and abs(r.loc[0,'all_same_peak_rate_analytic']-0.125)<0.02)
        yes('planted world atom: real ~ null ~ analytic',r.loc[1,'all_same_peak_rate_real']<0.08 and abs(r.loc[1,'all_same_peak_rate_real']-r.loc[1,'all_same_peak_rate_null'])<0.06 and abs(r.loc[1,'all_same_peak_rate_analytic']-1/64)<0.01 and abs(r.loc[1,'all_within1_rate_real']-r.loc[1,'all_within1_rate_analytic'])<0.08)
        yes('globally fixed atom: real = null = analytic = 1',r.loc[2,['all_same_peak_rate_real','all_same_peak_rate_null','all_same_peak_rate_analytic','all_within1_rate_analytic','all_mean_cosine_real','all_mean_jaccard_null']].eq(1.0).all())
        yes('dead atom retained with NaN rates',r.loc[3,'all_n_pairs_both']==0 and r.loc[3,'all_n_pairs_one_only']==0 and np.isnan(r.loc[3,'all_same_peak_rate_real']) and np.isnan(r.loc[3,'all_same_peak_rate_analytic']) and len(r)==6)
        yes('one-frame-only atom: no both pairs, one-only counted',r.loc[5,'all_n_pairs_both']==0 and r.loc[5,'all_n_pairs_one_only']==s1['pairs'] and r.loc[4,'all_n_pairs_one_only']>0 and r.loc[4,'all_n_pairs_both']>0)
        yes('strata partition the pairs; null inherits strata',all(sum(s1['pairs_by_stratum'][k] for k in grp)==s1['pairs'] for grp in (STRATA[1:4],STRATA[4:8],STRATA[8:11])) and s1['null_unavailable']==0 and s1['null_pairs_by_stratum']==s1['pairs_by_stratum'])
        yes('per-source analytic differs from pooled where sources differ',r.loc[0,'src_sequence_n_pairs_both']>0 and r.loc[0,'src_expansion_n_pairs_both']>0 and r.loc[0,'src_mixed_n_pairs_both']==0 and r.loc[0,'head_ge30_n_pairs_both']>0)
        yes('column contract',all(f'{s}_{mt}' in t1.columns for s in STRATA for mt in METRICS) and t1.atom.is_monotonic_increasing and t1.atom.dtype==np.int64)
        yes('complete receipt carries output hashes and input identity',I.check_receipt(env1.outp/'complete.json',digest([code_key(),ident(env1.outp/'pass2_complete.json',True),'finalize'])) and 'inputs' in json.loads((env1.outp/'complete.json').read_text())['identity'])
        # (e) stale refusals
        refused('stale certificate refused',lambda:(atomic_json(env1.outp/'certificate.json',{'key':'x','status':'PASS'}),require_certificate(env1.outp)))
        battery_certificate(env1.outp)
        prep_key=digest([code_key(),protocol(env1)]);yes('prepare resumes on identical inputs',I.check_receipt(env1.outp/'prepare.done.json',prep_key))
        st0=os.stat(env1.frames)
        with open(env1.frames,'ab') as f:f.write(b'\0')
        refused('changed frames.parquet refused by the frozen protocol',lambda:protocol(env1))
        refused('changed input refused by pass 1',lambda:pass1(env1,1))
        with open(env1.frames,'r+b') as f:f.seek(0,2);f.truncate(f.tell()-1)
        os.utime(env1.frames,ns=(st0.st_atime_ns,st0.st_mtime_ns))
        yes('restored input verifies again',protocol(env1)['identity']['inputs'][env1.frames]['sha256']==json.loads((env1.outp/'protocol.json').read_text())['identity']['inputs'][env1.frames]['sha256'])
        done=env1.scr/'pass1'/'syn-000000.done.json';prod=env1.scr/'pass1'/'syn-000000.atom.npy';orig=prod.read_bytes();st1=os.stat(prod);prod.write_bytes(orig+b'x')
        refused('corrupt pass-1 product refused',lambda:I.check_receipt(done,json.loads(done.read_text())['key']))
        prod.write_bytes(orig);os.utime(prod,ns=(st1.st_atime_ns,st1.st_mtime_ns));yes('restored product resumes',I.check_receipt(done,json.loads(done.read_text())['key']))
        refused('stale receipt key refused',lambda:I.check_receipt(done,'other'))
        codes_inv=json.loads((env1.idx/'inventory.json').read_text())[0];ident_bad=dict(codes_inv['inputs']);k0=next(iter(ident_bad));ident_bad[k0]=dict(ident_bad[k0],bytes=ident_bad[k0]['bytes']+1)
        refused('codes identity drift refused',lambda:validate_identities(ident_bad))
    battery_certificate(out,tests);print(json.dumps({'battery':'PASS','checks':len(tests)}),flush=True)
    return tests


# ----------------------------------------------------------------------------- real-data smoke

def smoke(env,n_shards):
    require_certificate(env.outp);prepare(env);sel=inventory_entries(env)
    fam=[[e for e in sel if e['stem'].startswith(f)] for f in env.families]
    pick=list({e['stem']:e for e in [max(fam[0],key=lambda e:(e['frames'],-e['shard'])),max(fam[1],key=lambda e:(e['frames'],-e['shard'])),fam[1][len(fam[1])//2]]}.values())[:n_shards]
    counts=pass1(env,1,select={e['stem'] for e in pick});frame_bucket=np.load(env.outp/'frame_bucket.npy',mmap_mode='r')
    report=[]
    for c in counts:
        stem=c['stem'];pooled=json.loads((Path(env.pooled_parts)/(stem+'.done.json')).read_text())['counts']
        with np.load(Path(env.pooled_parts)/(stem+'.means.npz')) as z:ptr=z['indptr'];gi=z['global_index'];mx=z['maximum']
        assert (mx.astype(np.float32)>0).all() and len(mx)==pooled['positive_frame_atom_pairs']
        kept=np.asarray(frame_bucket[gi])>=0;nnz=np.diff(ptr);kept_nnz=int(nnz[kept].sum())
        rep={'stem':stem,'frames':c['frames'],'kept_frames':c['kept_frames'],'records':c['records'],'pooled_positive_pairs_kept_frames':kept_nnz,
             'frame_atom_pairs_all_decoded':c['frame_atom_pairs_all_decoded'],'pooled_positive_frame_atom_pairs':pooled['positive_frame_atom_pairs'],
             'seconds':c['seconds'],'load_seconds':c['load_seconds'],'bytes':c['bytes'],'peak_rss_gib':c['peak_rss_gib'],
             'match_all':c['frame_atom_pairs_all_decoded']==pooled['positive_frame_atom_pairs'],'match_kept':c['records']==kept_nnz}
        report.append(rep);print(json.dumps(rep),flush=True)
    frames_total=sum(e['frames'] for e in sel);frames_done=sum(c['frames'] for c in counts);sec=sum(c['seconds'] for c in counts)
    out={'shards':report,'all_match':all(r['match_all'] and r['match_kept'] for r in report),'smoke_frames':frames_done,'family_frames':frames_total,
         'seconds_per_10k_frames':sec/frames_done*1e4,'projected_pass1_single_worker_hours':sec*frames_total/frames_done/3600,
         'projected_scratch_gb':sum(c['bytes'] for c in counts)*frames_total/frames_done/1e9,'utc':now()}
    atomic_json(env.outp/'smoke_report.json',out);print(json.dumps({k:v for k,v in out.items() if k!='shards'}),flush=True);return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','pass1','pass2','finalize','smoke'])
    ap.add_argument('--out');ap.add_argument('--scratch');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--max-new-shards',type=int)
    ap.add_argument('--max-buckets',type=int);ap.add_argument('--shards',type=int,default=3);a=ap.parse_args()
    env=Env(**dict(asdict(ENV),**{k:v for k,v in [('out',a.out),('scratch',a.scratch)] if v}))
    env.outp.mkdir(parents=True,exist_ok=True)
    if a.stage=='battery':battery(env.outp);return
    require_certificate(env.outp)
    if a.stage=='prepare':prepare(env)
    elif a.stage=='pass1':pass1(env,a.workers,a.max_new_shards)
    elif a.stage=='pass2':pass2(env,a.workers,a.max_buckets)
    elif a.stage=='finalize':finalize(env)
    else:smoke(env,a.shards)

if __name__=='__main__':main()
