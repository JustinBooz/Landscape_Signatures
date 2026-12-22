#!/usr/bin/env python
"""All-atom, all-image evidence collection. See v2/global_atom_landscape_prereg.md."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
import index_landscape_signal as I

ROOT=I.BASE/'global_atom_landscape_20260923'
SPEC=I.REPO/'v2/global_atom_landscape_prereg.md'
K=2
SEED=20260923


def code_key():return I.digest([I.ident(__file__,True),I.ident(Path(I.__file__),True),I.ident(SPEC,True)])


def save_json(p,v):I.atomic_json(p,v)


def state(m,ns,nt,np_):
    q=ns*m
    return dict(frame_count=np.zeros(m,np.uint64),region_count=np.zeros(m,np.uint64),
        max_sum=np.zeros(m,np.float64),max_square_sum=np.zeros(m,np.float64),
        position_mass=np.zeros((m,64),np.float64),peak_count=np.zeros((m,64),np.uint64),
        source_count=np.zeros((m,ns),np.uint64),stl_count=np.zeros((m,nt),np.uint64),
        places=np.zeros((m,(np_+63)//64),np.uint64),
        top_g=np.full((q,K),-1,np.int64),top_v=np.zeros((q,K),np.float32),
        top_p=np.full((q,K),-1,np.int32),top_peak=np.zeros((q,K),np.uint8),
        rnd_g=np.full((q,K),-1,np.int64),rnd_key=np.full((q,K),np.iinfo(np.uint64).max,np.uint64),
        rnd_v=np.zeros((q,K),np.float32),rnd_p=np.full((q,K),-1,np.int32),rnd_peak=np.zeros((q,K),np.uint8))


@njit(cache=True)
def hash_key(atom,g):
    x=np.uint64(g)^((np.uint64(atom)+np.uint64(SEED))*np.uint64(0x9E3779B97F4A7C15))
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return x^(x>>np.uint64(31))


@njit(cache=True)
def better(kind,v,g,key,v0,g0,key0):
    if g0<0:return True
    if kind==0:return v>v0 or (v==v0 and g<g0)
    return key<key0 or (key==key0 and g<g0)


@njit(cache=True)
def offer(kind,q,g,v,p,peak,key,gs,vs,ps,peaks,keys):
    # Keep exactly K best distinct places; K is deliberately small.
    slot=-1
    for j in range(gs.shape[1]):
        if ps[q,j]==p and gs[q,j]>=0:
            if not better(kind,v,g,key,vs[q,j],gs[q,j],keys[q,j]):return
            slot=j;break
    if slot<0:
        for j in range(gs.shape[1]):
            if gs[q,j]<0:slot=j;break
    if slot<0:
        slot=0
        for j in range(1,gs.shape[1]):
            if better(kind,vs[q,slot],gs[q,slot],keys[q,slot],vs[q,j],gs[q,j],keys[q,j]):slot=j
        if not better(kind,v,g,key,vs[q,slot],gs[q,slot],keys[q,slot]):return
    gs[q,slot]=g;vs[q,slot]=v;ps[q,slot]=p;peaks[q,slot]=peak;keys[q,slot]=key


@njit(cache=True)
def accumulate(ip,ix,v,norms,gi,valid,src,stl,place,
               fc,rc,ms,mss,pm,pc,sc,tc,pb,tg,tv,tp,tpeak,rg,rkey,rv,rp,rpeak):
    m=len(fc);stamp=np.full(m,-1,np.int64);mx=np.zeros(m,np.float32);peak=np.zeros(m,np.uint8)
    touched=np.empty(m,np.int32);dummy=np.zeros(tg.shape,np.uint64)
    for f in range(len(gi)):
        if not valid[f]:continue
        n=0;g=gi[f];s=src[f];t=stl[f];p=place[f]
        for r in range(64):
            row=f*64+r
            if not np.isfinite(norms[row]) or norms[row]<=0:continue
            for j in range(ip[row],ip[row+1]):
                a=int(ix[j]);value=v[j]
                if value<=0:continue
                rc[a]+=1;pm[a,r]+=value
                if stamp[a]!=f:
                    stamp[a]=f;mx[a]=value;peak[a]=r;touched[n]=a;n+=1
                elif value>mx[a]:mx[a]=value;peak[a]=r
        for j in range(n):
            a=touched[j];value=mx[a];pk=peak[a]
            fc[a]+=1;ms[a]+=value;mss[a]+=np.float64(value)*value
            pc[a,pk]+=1;sc[a,s]+=1;tc[a,t]+=1
            pb[a,p//64] |= np.uint64(1)<<np.uint64(p%64)
            q=s*m+a
            offer(0,q,g,value,p,pk,np.uint64(0),tg,tv,tp,tpeak,dummy)
            offer(1,q,g,value,p,pk,hash_key(a,g),rg,rv,rp,rpeak,rkey)


STATE_ARGS=['frame_count','region_count','max_sum','max_square_sum','position_mass','peak_count','source_count','stl_count','places',
            'top_g','top_v','top_p','top_peak','rnd_g','rnd_key','rnd_v','rnd_p','rnd_peak']
SUM_FIELDS=['frame_count','region_count','max_sum','max_square_sum','position_mass','peak_count','source_count','stl_count']


def add_shard(st,ip,ix,v,norms,gi,valid,src,stl,place):
    accumulate(ip,ix,v,norms,gi,valid,src,stl,place,*[st[k] for k in STATE_ARGS])


@njit(cache=True)
def merge_samples(tg,tv,tp,tpk,rg,rkey,rv,rp,rpk,og,ov,op,opk,orr,ork,orv,orp,orpk):
    dummy=np.zeros(tg.shape,np.uint64)
    for q in range(len(tg)):
        for j in range(tg.shape[1]):
            if og[q,j]>=0:offer(0,q,og[q,j],ov[q,j],op[q,j],opk[q,j],np.uint64(0),tg,tv,tp,tpk,dummy)
            if orr[q,j]>=0:offer(1,q,orr[q,j],orv[q,j],orp[q,j],orpk[q,j],ork[q,j],rg,rv,rp,rpk,rkey)


def merge(a,b):
    for key in SUM_FIELDS:a[key]+=b[key]
    a['places']|=b['places']
    names=['top_g','top_v','top_p','top_peak','rnd_g','rnd_key','rnd_v','rnd_p','rnd_peak']
    merge_samples(*[a[k] for k in names],*[b[k] for k in names])


def sample_signature(st):
    return {kind:sorted((q,int(g),float(st[kind+'_v'][q,j]),int(st[kind+'_p'][q,j]),int(st[kind+'_peak'][q,j]))
            for q,row in enumerate(st[kind+'_g']) for j,g in enumerate(row) if g>=0) for kind in ['top','rnd']}


def battery(out):
    tests=[]
    def yes(name,v):assert v,name;tests.append(name)
    rng=np.random.default_rng(42);n=13;m=9
    dense=np.where(rng.random((n,64,m))>.91,rng.integers(1,8,(n,64,m)),0).astype(np.float32)
    dense[:,:,8]=0;dense[0,0,0]=9;dense[0,63,0]=9
    gi=np.arange(n,dtype=np.int64);valid=np.ones(n,np.bool_);valid[1]=False
    norms=np.ones(n*64,np.float32);norms[2*64]=0;norms[3*64+7]=np.nan
    src=np.arange(n)%2;typ=np.arange(n)%3;place=np.arange(n)//2;place[-1]=65
    def run(start=0,stop=n,tt=typ):
        dd=dense[start:stop];ix=[];vv=[];ip=[0]
        for row in dd.reshape(-1,m):
            ix.extend(np.flatnonzero(row)[::-1]);vv.extend(row[row>0][::-1]);ip.append(len(ix))
        st=state(m,2,3,70)
        add_shard(st,np.array(ip),np.array(ix,np.int16),np.array(vv,np.float32),norms[start*64:stop*64],gi[start:stop],valid[start:stop],src[start:stop],tt[start:stop],place[start:stop])
        return st
    st=run();ref=dense.copy();ref[~valid]=0;ref.reshape(-1,m)[~(np.isfinite(norms)&(norms>0))]=0
    maxima=ref.max(axis=1);active=maxima>0
    yes('all atom frame counts',np.array_equal(st['frame_count'],active.sum(axis=0)))
    yes('all region counts',np.array_equal(st['region_count'],(ref>0).sum(axis=(0,1))))
    yes('max sums',np.allclose(st['max_sum'],maxima.sum(axis=0)))
    yes('max square sums',np.allclose(st['max_square_sum'],(maxima**2).sum(axis=0)))
    yes('position activation mass',np.array_equal(st['position_mass'],ref.sum(axis=0).T))
    yes('zero support retained',len(st['frame_count'])==m and st['frame_count'][8]==0)
    yes('missing input bias removed',not any(g==1 for kind in sample_signature(st).values() for _,g,*_ in kind))
    for a in range(m):
        ph=np.bincount(ref[:,:,a].argmax(axis=1)[active[:,a]],minlength=64)
        assert np.array_equal(st['peak_count'][a],ph)
    tests.append('peak orientation and lowest tied region')
    yes('place bit beyond 64',bool(st['places'][:8,1].any()))
    for s in range(2):assert np.array_equal(st['source_count'][:,s],active[src==s].sum(axis=0))
    tests.append('source separation')
    for t in range(3):assert np.array_equal(st['stl_count'][:,t],active[typ==t].sum(axis=0))
    tests.append('STL counts contextual')
    changed=run(tt=(typ+1)%3)
    yes('STL invariant sampling and eligibility',sample_signature(st)==sample_signature(changed) and np.array_equal(st['frame_count'],changed['frame_count']))
    left=run(0,6);right=run(6,n);merge(left,right)
    yes('batch invariant counts',all(np.allclose(left[k],st[k]) for k in SUM_FIELDS))
    yes('batch invariant place support',np.array_equal(left['places'],st['places']))
    yes('batch invariant examples',sample_signature(left)==sample_signature(st))
    for kind in ['top','rnd']:
        for q,row in enumerate(st[kind+'_g']):
            p=st[kind+'_p'][q][row>=0];assert len(set(p.tolist()))==len(p)
    tests.append('distinct-place example cap')
    # Dense independent selection oracle, including hash ordering and strength ties.
    for s in range(2):
        for a in range(m):
            for kind in ['top','rnd']:
                candidates=[g for g in range(n) if src[g]==s and active[g,a]]
                candidates.sort(key=lambda g:(-float(maxima[g,a]),g) if kind=='top' else (int(hash_key(a,g)),g))
                expected=[];seen=set()
                for g in candidates:
                    if place[g] in seen:continue
                    expected.append(g);seen.add(place[g])
                    if len(expected)==K:break
                got=st[kind+'_g'][s*m+a];assert set(got[got>=0])==set(expected)
    tests.append('dense top/hash selection oracle')
    yes('hash reproducibility',hash_key(7,93)==hash_key(7,93) and hash_key(7,93)!=hash_key(8,93))
    # Inherit the separately certified identity, invalid-input and resumability implementation.
    cert=json.loads((I.OUT/'certificate.json').read_text());yes('base certificate current',cert['key']==I.code_key() and cert['status']=='PASS')
    out.mkdir(parents=True,exist_ok=True);save_json(out/'certificate.json',{'key':code_key(),'status':'PASS','checks':len(tests),'tests':tests,'base_checks':cert['passed']})
    print(json.dumps({'battery':'PASS','checks':len(tests),'base_checks':cert['passed']}),flush=True)


def prepare(out):
    prep=I.OUT/'prepare.done.json';p=json.loads(prep.read_text())
    assert p['key']==I.digest([I.code_key(),I.inputs()])
    key=I.digest([code_key(),I.ident(prep,True)])
    done=out/'prepare.done.json'
    if I.check_receipt(done,key):return json.loads((out/'config.json').read_text())
    # Only common input products, not the first scan's selected atom features, are reused.
    for path,identity in p['products'].items():assert I.ident(path,True)==identity
    source_names=set();place_ids=set()
    files=sorted((I.OUT/'metadata').glob('*.parquet'))
    for f in files:
        d=pd.read_parquet(f,columns=['source','cell_id']);source_names.update(d.source.fillna('unknown'));place_ids.update(d.cell_id)
    sources=sorted(source_names);places=np.array(sorted(place_ids),np.int64);ns=len(sources)
    source_map={s:i for i,s in enumerate(sources)}
    source=np.empty(I.N,np.uint8);stl=np.empty(I.N,np.uint8);place=np.empty(I.N,np.int32)
    for f in files:
        d=pd.read_parquet(f,columns=['global_index','source','cell_id','stl_type']);g=d.global_index.to_numpy()
        source[g]=d.source.fillna('unknown').map(source_map).to_numpy();place[g]=np.searchsorted(places,d.cell_id.to_numpy())
        types=d.stl_type.to_numpy();assert np.all((types==-1)|((types>=1)&(types<=39)))
        stl[g]=np.where(types<0,0,types)
    products=[]
    for name,v in [('source',source),('stl',stl),('place',place),('place_ids',places)]:
        f=out/(name+'.npy');np.save(f,v);products.append(f)
    inv=json.loads((I.OUT/'inventory.json').read_text());batches=[inv[j:j+32] for j in range(0,len(inv),32)]
    config={'sources':sources,'places':len(places),'atoms':I.M,'stl_categories':40,'batches':len(batches),'total_frames':I.N,'seed':SEED,'K_per_source_per_arm':K,'base_prepare_identity':I.ident(prep,True)}
    for name,value in [('config.json',config),('batches.json',batches)]:save_json(out/name,value);products.append(out/name)
    I.receipt(done,key,products);return config


def worker(task):
    output,b,inv,rootkey=task;out=Path(output);config=json.loads((out/'config.json').read_text());stem=f'batch-{b:04d}'
    key=I.digest([rootkey,inv]);done=out/'parts'/(stem+'.done.json')
    for sh in inv:
        for p,i in sh['inputs'].items():assert I.ident(p,'sha256' in i)==i,f'input drift {p}'
    if I.check_receipt(done,key):return json.loads(done.read_text())['counts']
    start=time.perf_counter();st=state(I.M,len(config['sources']),40,config['places'])
    source,typ,place=[np.load(out/(n+'.npy'),mmap_mode='r') for n in ['source','stl','place']]
    valid=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r');expected_shard=np.load(I.OUT/'native_shard.npy',mmap_mode='r');expected_local=np.load(I.OUT/'native_local.npy',mmap_mode='r')
    n=0;nv=0
    for sh in inv:
        name=sh['stem'];gi=np.load(I.CODES/(name+'.global_index.npy'));I.check_rows(gi,expected_shard,expected_local,sh['shard'])
        with np.load(I.CODES/(name+'.codes.npz')) as z:ip=z['indptr'];ix=z['indices'];v=z['data'].astype(np.float32);shape=z['shape']
        norms=np.load(I.CODES/(name+'.norms.npy')).astype(np.float32)
        assert np.array_equal(shape,[len(gi)*64,I.M]) and len(norms)==len(gi)*64
        assert len(ip)==len(gi)*64+1 and ip[0]==0 and ip[-1]==len(ix)==len(v) and np.all(np.diff(ip)>=0)
        assert len(ix)==0 or (ix.min()>=0 and ix.max()<I.M and np.isfinite(v).all() and (v>=0).all())
        add_shard(st,ip,ix,v,norms,gi,valid[gi],source[gi],typ[gi],place[gi])
        n+=len(gi);nv+=int(valid[gi].sum())
    dest=out/'parts'/(stem+'.npz');I.atomic_npz(dest,**st)
    counts={'batch':b,'frames':n,'decoded_frames':nv,'seconds':time.perf_counter()-start,'region_firings':int(st['region_count'].sum()),'frame_atom_pairs':int(st['frame_count'].sum())}
    I.receipt(done,key,[dest],counts=counts)
    return counts


def scan(out,workers,limit):
    config=prepare(out);rootkey=I.digest([code_key(),I.ident(out/'prepare.done.json',True)])
    batches=json.loads((out/'batches.json').read_text());(out/'parts').mkdir(exist_ok=True)
    tasks=[(str(out),b,inv,rootkey) for b,inv in enumerate(batches)]
    if limit is not None:tasks=tasks[:limit]
    counts=[];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for f in as_completed(futures):
            c=f.result();counts.append(c);print(json.dumps(c),flush=True)
            save_json(out/'progress.json',{'complete':False,'batches_complete_this_invocation':len(counts),'total_batches':len(batches),'frames_complete_this_invocation':sum(x['frames'] for x in counts),'seconds':time.perf_counter()-start,'workers':workers})
    if len(counts)==len(batches):reduce(out)


def reduce(out):
    config=json.loads((out/'config.json').read_text());batches=json.loads((out/'batches.json').read_text())
    rootkey=I.digest([code_key(),I.ident(out/'prepare.done.json',True)]);key=I.digest([rootkey,'reduce'])
    if I.check_receipt(out/'complete.json',key):return
    total=state(I.M,len(config['sources']),40,config['places']);counts=[]
    for b,inv in enumerate(batches):
        done=out/'parts'/f'batch-{b:04d}.done.json';assert I.check_receipt(done,I.digest([rootkey,inv]))
        counts.append(json.loads(done.read_text())['counts'])
        with np.load(out/'parts'/f'batch-{b:04d}.npz') as z:merge(total,{k:z[k] for k in total})
    assert sum(c['frames'] for c in counts)==I.N
    assert sum(c['decoded_frames'] for c in counts)==int(np.load(I.OUT/'patch_decode_valid.npy').sum())
    dest=out/'statistics.npz';I.atomic_npz(dest,**total)
    # Count bits in bounded rows, preserving all 32,768 atoms including zero support.
    pc=np.array([sum(int(x).bit_count() for x in row) for row in total['places']],np.int32)
    terms=pd.read_parquet(I.OUT/'region_catalog.parquet').drop(columns=['localized_in_this_generation'])
    table=pd.DataFrame({'atom':np.arange(I.M),'frames_present':total['frame_count'],'regions_present':total['region_count'],
        'adaptive_places_present':pc,'max_activation_sum':total['max_sum'],'max_activation_square_sum':total['max_square_sum'],
        'mean_max_when_present':np.divide(total['max_sum'],total['frame_count'],out=np.zeros(I.M),where=total['frame_count']>0),
        'peak_position':total['peak_count'].argmax(axis=1),'source_count':(total['source_count']>0).sum(axis=1),
        'stl_type_count_context_only':(total['stl_count'][:,1:39]>0).sum(axis=1),
        'evidence_status':np.where(total['frame_count']>0,'measured; photographic assessment pending','no valid activation observed'),
        'landscape_assessment':'unreviewed','eligible_for_landscape_review':True})
    table=table.merge(terms,on='atom',validate='one_to_one')
    table.loc[table.frames_present==0,'peak_position']=-1
    tp=out/'atoms.parquet';I.atomic_parquet(tp,pa.Table.from_pandas(table,preserve_index=False))
    rows=[]
    for kind in ['top','rnd']:
        for q,row in enumerate(total[kind+'_g']):
            for j,g in enumerate(row):
                if g<0:continue
                rows.append({'atom':q%I.M,'source':config['sources'][q//I.M],'arm':'strong' if kind=='top' else 'hash_sampled',
                    'global_index':int(g),'activation':float(total[kind+'_v'][q,j]),'place_index':int(total[kind+'_p'][q,j]),'peak':int(total[kind+'_peak'][q,j]),
                    'sample_key_uint64':str(int(total['rnd_key'][q,j])) if kind=='rnd' else None})
    ex=pd.DataFrame(rows).sort_values(['atom','arm','source','global_index']);ep=out/'examples.parquet';I.atomic_parquet(ep,pa.Table.from_pandas(ex,preserve_index=False))
    summary={'complete':True,'frames':I.N,'decoded_frames':sum(c['decoded_frames'] for c in counts),'atoms':I.M,
        'atoms_with_valid_activation':int((total['frame_count']>0).sum()),'selected_examples':len(ex),'unique_example_frames':int(ex.global_index.nunique()),
        'selection_uses_stl':False,'landscape_meanings_certified':0,'scope':'Full-corpus measurements for every atom; semantic/photo review remains separately explicit.'}
    save_json(out/'summary.json',summary);I.receipt(out/'complete.json',key,[dest,tp,ep,out/'summary.json'],summary=summary)
    save_json(out/'progress.json',summary);print(json.dumps(summary),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','scan','reduce']);ap.add_argument('--out',type=Path,default=ROOT);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--max-batches',type=int);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=='battery':battery(a.out);return
    c=json.loads((a.out/'certificate.json').read_text());assert c['status']=='PASS' and c['key']==code_key()
    if a.stage=='prepare':prepare(a.out)
    elif a.stage=='scan':scan(a.out,a.workers,a.max_batches)
    else:reduce(a.out)

if __name__=='__main__':main()
