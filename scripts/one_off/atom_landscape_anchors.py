#!/usr/bin/env python
"""Word-free full-dictionary STL and cross-source place corroboration."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import html
import json
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit
from scipy import sparse
import index_landscape_signal as I
import global_atom_landscape as G

OUT=G.ROOT/'anchors'
SPEC=I.REPO/'v2/atom_landscape_anchors_prereg.md'
SEED=2026092313

def key():return I.digest([I.ident(__file__,True),I.ident(SPEC,True),I.ident(Path(I.__file__),True)])

@njit(cache=True)
def mix(g):
    x=np.uint64(g)+np.uint64(SEED)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return x^(x>>np.uint64(31))

@njit(cache=True)
def choose(valid,src,place,nplaces,ns):
    gs=np.full((nplaces,ns),-1,np.int64);keys=np.full((nplaces,ns),np.uint64(0xffffffffffffffff),np.uint64)
    for g in range(len(valid)):
        if not valid[g]:continue
        p=place[g];s=src[g];h=mix(g)
        if h<keys[p,s]:keys[p,s]=h;gs[p,s]=g
    return gs

@njit(cache=True)
def folds(ids):
    out=np.empty(len(ids),np.uint8)
    for i in range(len(ids)):out[i]=mix(ids[i])%3
    return out

def presence(ip,ix,v,norms,valid):
    # Stored codes/norms may be fp16, which Numba's CPU array model cannot lower.
    return _presence(ip,ix,np.asarray(v,dtype=np.float32),np.asarray(norms,dtype=np.float32),valid)

@njit(cache=True)
def _presence(ip,ix,v,norms,valid):
    # Every active atom once per frame; sorted column order is immaterial downstream.
    stamp=np.full(I.M,-1,np.int32);ptr=np.zeros(len(valid)+1,np.int64)
    indices=np.empty(len(ix),np.int16);k=0
    for f in range(len(valid)):
        if valid[f]:
            for r in range(64):
                row=f*64+r
                if not np.isfinite(norms[row]) or norms[row]<=0:continue
                for q in range(ip[row],ip[row+1]):
                    a=ix[q]
                    if v[q]>0 and stamp[a]!=f:indices[k]=a;k+=1;stamp[a]=f
        ptr[f+1]=k
    return ptr,indices[:k].copy()

@njit(cache=True)
def add_counts(ptr,ix,valid,groups,counts,totals):
    for f in range(len(valid)):
        if not valid[f]:continue
        group=groups[f];totals[group]+=1
        for q in range(ptr[f],ptr[f+1]):counts[group,ix[q]]+=1

def brier(counts,n,p):
    return counts*(1-p)**2+(n[...,None]-counts)*p**2

def context_scores(counts,n):
    # 3 folds, sources, 40 STL values, atoms. Fit folds 0/1, freeze predictions for fold 2.
    c=counts[:2,:,1:39].sum(axis=0,dtype=np.float64);nn=n[:2,:,1:39].sum(axis=0,dtype=np.float64)
    ct=counts[2,:,1:39].astype(np.float64);nt=n[2,:,1:39].astype(np.float64)
    source=c.sum(axis=1)/np.maximum(nn.sum(axis=1),1)[:,None]
    stl=c.sum(axis=0)/np.maximum(nn.sum(axis=0),1)[:,None]
    psource=np.broadcast_to(source[:,None,:],c.shape)
    pstl=np.broadcast_to(stl[None,:,:],c.shape)
    joint_source=(c+20*psource)/(nn[:,:,None]+20)
    joint_stl=(c+20*pstl)/(nn[:,:,None]+20)
    mask=(nn>=20)&(nt>0);support=int(nt[mask].sum())
    def loss(p):return (brier(ct,nt,p)*mask[:,:,None]).sum(axis=(0,1))/max(support,1)
    ls=loss(psource);lj=loss(joint_source);lt=loss(pstl);lk=loss(joint_stl)
    rows={'stl_gain_given_source':np.divide(ls-lj,ls,out=np.full_like(ls,np.nan),where=ls>1e-12),
          'source_gain_given_stl':np.divide(lt-lk,lt,out=np.full_like(lt,np.nan),where=lt>1e-12),
          'source_baseline_brier':ls,'source_stl_brier':lj,'stl_baseline_brier':lt,'stl_source_brier':lk}
    transferred=[];transfer_support=[]
    for s in range(len(c)):
        other=np.arange(len(c))!=s;have=nn[other]>=20
        denom=have.sum(axis=0);supported=(denom>=2)&(nt[s]>0)
        # Equal-source mean prevents the largest provider defining the external relation.
        prediction=(joint_source[other]*have[:,:,None]).sum(axis=0)/np.maximum(denom,1)[:,None]
        baseline=(psource[other]*have[:,:,None]).sum(axis=0)/np.maximum(denom,1)[:,None]
        a=brier(ct[s],nt[s],baseline)[supported].sum(axis=0);b=brier(ct[s],nt[s],prediction)[supported].sum(axis=0)
        transferred.append(np.divide(a-b,a,out=np.full_like(a,np.nan),where=a>1e-12));transfer_support.append(int(nt[s,supported].sum()))
    transfer=np.array(transferred)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);rows['stl_transfer_mean']=np.nanmean(transfer,axis=0)
    return rows,transfer,dict(spatial_test_frames=support,transfer_test_frames_by_source=transfer_support)

def paired_binary(x,y):
    n=x.shape[0];sx=np.asarray(x.sum(axis=0)).ravel();sy=np.asarray(y.sum(axis=0)).ravel()
    xy=np.asarray(x.multiply(y).sum(axis=0)).ravel();den=np.sqrt(sx*(n-sx)*sy*(n-sy))
    supported=(sx>=5)&(sy>=5)&(sx<=n-5)&(sy<=n-5)&(den>0)
    return np.divide(n*xy-sx*sy,den,out=np.full(x.shape[1],np.nan),where=supported)

def derange(types,seed):
    rng=np.random.default_rng(seed);left=[];right=[]
    for t in sorted(set(types)):
        ids=np.flatnonzero(types==t)
        if len(ids)<2:continue
        perm=rng.permutation(ids);left.extend(perm);right.extend(np.roll(perm,1))
    return np.array(left,dtype=int),np.array(right,dtype=int)

def battery():
    tests=[]
    def yes(name,v):assert v,name;tests.append(name)
    dense=np.zeros((3,64,6),np.float32);dense[0,0,2]=1;dense[0,63,2]=4;dense[0,1,5]=2;dense[1,0,1]=9;dense[2,7,4]=3
    csr=sparse.csr_matrix(dense.reshape(-1,6));norm=np.ones(192);valid=np.array([True,False,True]);norm[135]=0
    ptr,ix=presence(csr.indptr,csr.indices,csr.data,norm,valid)
    yes('dense presence repeated regions oracle',ptr.tolist()==[0,2,2,2] and set(ix)=={2,5})
    p16,i16=presence(csr.indptr,csr.indices,csr.data.astype(np.float16),norm.astype(np.float16),valid)
    yes('production fp16 values and norms accepted',np.array_equal(ptr,p16) and np.array_equal(ix,i16))
    yes('decoded missing bias and invalid norms excluded',1 not in ix and 4 not in ix)
    counts=np.zeros((6,I.M),np.uint32);totals=np.zeros(6,np.uint64);group=np.array([4,3,1])
    add_counts(ptr,ix,valid,group,counts,totals)
    yes('source type fold denominator accounting',totals.tolist()==[0,1,0,0,1,0] and counts[4,2]==1 and counts.sum()==2)
    c2=np.zeros_like(counts);n2=np.zeros_like(totals)
    for start,stop in [(0,1),(1,3)]:add_counts(ptr[start:stop+1]-ptr[start],ix[ptr[start]:ptr[stop]],valid[start:stop],group[start:stop],c2,n2)
    yes('chunk invariance',np.array_equal(counts,c2) and np.array_equal(totals,n2))
    selected=choose(np.ones(8,np.bool_),np.array([0,0,0,1,1,0,1,1]),np.array([0,0,1,0,1,1,0,1]),2,2)
    yes('one frame each place source',selected.shape==(2,2) and len(np.unique(selected))==4)
    yes('STL independent selection',np.array_equal(selected,choose(np.ones(8,np.bool_),np.array([0,0,0,1,1,0,1,1]),np.array([0,0,1,0,1,1,0,1]),2,2)))
    ids=np.array([2**60+5,2**59+7,2**58+12],np.int64);yes('int64 stable spatial folds',np.array_equal(folds(ids),folds(ids.copy())))
    tt=np.array([1,1,1,2,2,3]);left,right=derange(tt,9)
    yes('same-type different-place baseline',len(left)==5 and np.all(left!=right) and np.array_equal(tt[left],tt[right]))
    rng=np.random.default_rng(5);a=(rng.random((100,5))>.6).astype(float);b=(rng.random((100,5))>.6).astype(float)
    r=paired_binary(sparse.csr_matrix(a),sparse.csr_matrix(b));ref=np.array([np.corrcoef(a[:,j],b[:,j])[0,1] for j in range(5)])
    yes('binary correlation dense oracle',np.allclose(r,ref))
    yes('constant feature missing',np.isnan(paired_binary(sparse.csr_matrix(np.ones((100,1))),sparse.csr_matrix(b[:,:1]))).all())
    n=np.zeros((3,3,40),np.uint64);n[:,:,1:3]=100;c=np.zeros((3,3,40,2),np.uint32)
    for s in range(3):c[:,s,1:3,0]=(s+1)*20
    c[:,:,1,1]=10;c[:,:,2,1]=90
    scores,transfer,_=context_scores(c,n)
    yes('source-only synthetic has no STL gain',abs(scores['stl_gain_given_source'][0])<1e-10)
    yes('landscape context synthetic generalizes',scores['stl_gain_given_source'][1]>.5 and np.nanmin(transfer[:,1])>.5)
    yes('source effect recovered within STL',scores['source_gain_given_stl'][0]>.05)
    OUT.mkdir(parents=True,exist_ok=True);I.atomic_json(OUT/'certificate.json',dict(key=key(),status='PASS',checks=len(tests),tests=tests));print(f'Anchor battery PASS {len(tests)}',flush=True)

def prepare():
    cert=json.loads((OUT/'certificate.json').read_text());assert cert['key']==key() and cert['status']=='PASS'
    evidence=[G.ROOT/'complete.json',I.OUT/'prepare.done.json',G.ROOT/'source.npy',G.ROOT/'stl.npy',
              G.ROOT/'place.npy',G.ROOT/'place_ids.npy',I.OUT/'patch_decode_valid.npy',I.OUT/'inventory.json']
    rootkey=I.digest([key(),[I.ident(p,True) for p in evidence]])
    done=OUT/'prepare.done.json'
    if I.check_receipt(done,rootkey):return rootkey
    config=json.loads((G.ROOT/'config.json').read_text());src=np.load(G.ROOT/'source.npy',mmap_mode='r');place=np.load(G.ROOT/'place.npy',mmap_mode='r');valid=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r')
    chosen=choose(valid,src,place,config['places'],len(config['sources']));fold=folds(np.load(G.ROOT/'place_ids.npy'))
    products=[]
    for name,value in [('chosen',chosen),('fold',fold)]:
        p=OUT/(name+'.npy');np.save(p,value);products.append(p)
    I.receipt(done,rootkey,products,selected_frames=int((chosen>=0).sum()),all_frames=I.N)
    print(json.dumps({'selected_place_source_frames':int((chosen>=0).sum()),'places':len(chosen)}),flush=True);return rootkey

def worker(task):
    batch,inventory,rootkey=task;stem=f'batch-{batch:04d}';done=OUT/'parts'/(stem+'.done.json');k=I.digest([rootkey,inventory])
    if I.check_receipt(done,k):return json.loads(done.read_text())['counts']
    config=json.loads((G.ROOT/'config.json').read_text());ns=len(config['sources']);count=np.zeros((3*ns*40,I.M),np.uint32);den=np.zeros(3*ns*40,np.uint64)
    src=np.load(G.ROOT/'source.npy',mmap_mode='r');stl=np.load(G.ROOT/'stl.npy',mmap_mode='r');place=np.load(G.ROOT/'place.npy',mmap_mode='r');decoded=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r')
    chosen=np.load(OUT/'chosen.npy');fold=np.load(OUT/'fold.npy');selected=np.zeros(I.N,np.bool_);selected[chosen[chosen>=0]]=True
    expected_shard=np.load(I.OUT/'native_shard.npy',mmap_mode='r');expected_local=np.load(I.OUT/'native_local.npy',mmap_mode='r')
    selected_g=[];matrices=[];total=0;valid_total=0
    for inv in inventory:
        name=inv['stem']
        for path,identity in inv['inputs'].items():assert I.ident(path,'sha256' in identity)==identity,f'input drift {path}'
        gi=np.load(I.CODES/(name+'.global_index.npy'));I.check_rows(gi,expected_shard,expected_local,inv['shard'])
        with np.load(I.CODES/(name+'.codes.npz')) as z:ip=z['indptr'];ix=z['indices'];v=z['data'].astype(np.float32);shape=z['shape']
        norm=np.load(I.CODES/(name+'.norms.npy'));valid=decoded[gi]
        assert np.array_equal(shape,[len(gi)*64,I.M]) and len(norm)==shape[0]
        assert len(ip)==shape[0]+1 and ip[0]==0 and ip[-1]==len(ix)==len(v) and (np.diff(ip)>=0).all()
        assert (ix>=0).all() and (ix<I.M).all() and np.isfinite(v).all() and (v>=0).all()
        ptr,indices=presence(ip,ix,v,norm,valid)
        group=(fold[place[gi]].astype(np.int64)*ns+src[gi])*40+stl[gi]
        add_counts(ptr,indices,valid,group,count,den)
        hit=selected[gi];matrix=sparse.csr_matrix((np.ones(len(indices),np.float32),indices.astype(np.int32),ptr),shape=(len(gi),I.M))
        matrices.append(matrix[hit]);selected_g.append(gi[hit]);total+=len(gi);valid_total+=int(valid.sum())
    sp=OUT/'parts'/(stem+'.reference.npz');sparse.save_npz(sp,sparse.vstack(matrices,format='csr'))
    cp=OUT/'parts'/(stem+'.counts.npz');I.atomic_npz(cp,count=count.reshape(3,ns,40,I.M),den=den.reshape(3,ns,40),global_index=np.concatenate(selected_g))
    cc=dict(frames=total,valid_frames=valid_total,reference_frames=sum(map(len,selected_g)),batches=1)
    I.receipt(done,k,[sp,cp],counts=cc);return cc

def reduce(rootkey):
    config=json.loads((G.ROOT/'config.json').read_text());ns=len(config['sources']);counts=np.zeros((3,ns,40,I.M),np.uint64);den=np.zeros((3,ns,40),np.uint64);mats=[];rows=[]
    for f in sorted((OUT/'parts').glob('*.counts.npz')):
        with np.load(f) as z:counts+=z['count'];den+=z['den'];rows.append(z['global_index'])
        mats.append(sparse.load_npz(f.with_name(f.name.replace('.counts.npz','.reference.npz'))))
    assert den.sum()==int(np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r').sum())
    x=sparse.vstack(mats,format='csr');gi=np.concatenate(rows);order=np.argsort(gi);gi=gi[order];x=x[order]
    assert len(gi)==len(np.unique(gi));chosen=np.load(OUT/'chosen.npy');fold=np.load(OUT/'fold.npy');stl=np.load(G.ROOT/'stl.npy',mmap_mode='r')
    assert np.array_equal(gi,np.sort(chosen[chosen>=0]))
    scores,transfer,support=context_scores(counts,den);atoms=pd.DataFrame({'atom':np.arange(I.M),**scores})
    for s,name in enumerate(config['sources']):atoms['stl_transfer_'+name]=transfer[s]
    pair_meta=[];pair_values=[];gaps=[]
    for f in range(3):
        fold_gaps=[]
        for a in range(ns):
            for b in range(a+1,ns):
                places=np.flatnonzero((fold==f)&(chosen[:,a]>=0)&(chosen[:,b]>=0))
                ga=chosen[places,a];gb=chosen[places,b];types=stl[ga]
                known=(types>0)&(types<39)&(types==stl[gb]);ga=ga[known];gb=gb[known];types=types[known]
                left,right=derange(types,SEED+f*100+a*10+b)
                if len(left)<50:continue
                xx=x[np.searchsorted(gi,ga[left])];yy=x[np.searchsorted(gi,gb[left])];shuffled=x[np.searchsorted(gi,gb[right])]
                same=paired_binary(xx,yy);different=paired_binary(xx,shuffled);gap=same-different
                pair_meta.append(dict(fold=f,source_a=config['sources'][a],source_b=config['sources'][b],matched_places=len(left)))
                pair_values.append(np.stack([same,different,gap]));fold_gaps.append(gap)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            median=np.nanmedian(np.array(fold_gaps),axis=0) if fold_gaps else np.full(I.M,np.nan)
        atoms[f'place_repeatability_gap_fold{f}']=median
        atoms[f'supported_source_pairs_fold{f}']=np.sum(np.isfinite(fold_gaps),axis=0) if fold_gaps else np.zeros(I.M,dtype=int)
    atoms['semantic_status']='corroboration only; no landscape exclusion or admission'
    ap=OUT/'atoms.parquet';I.atomic_parquet(ap,pa.Table.from_pandas(atoms,preserve_index=False))
    pp=OUT/'place_pairs.npz';I.atomic_npz(pp,values=np.array(pair_values,dtype=np.float32))
    jp=OUT/'place_pairs.json';I.atomic_json(jp,pair_meta)
    summary=dict(all_atoms=I.M,frames=I.N,decoded_frames=int(den.sum()),place_source_reference_frames=len(gi),source_pairs_by_fold=len(pair_meta),**support,
        positive_stl_gain=int((atoms.stl_gain_given_source>0).sum()),positive_source_gain=int((atoms.source_gain_given_stl>0).sum()),
        scope='Full-corpus, place-disjoint descriptive context/capture effects; no spatial-block independence, semantic admission or p-values; pair tests use one frame per place/source.')
    I.atomic_json(OUT/'summary.json',summary)
    publish(atoms)
    I.receipt(OUT/'complete.json',rootkey,[ap,pp,jp,OUT/'summary.json',OUT/'index.html'])
    print(json.dumps(summary),flush=True)

def publish(atoms):
    meta=pd.read_parquet(G.ROOT/'atoms.parquet')[['atom','ranked_terms']];d=atoms.merge(meta,on='atom');records=[]
    for r in d.to_dict('records'):
        records.append(dict(atom=int(r['atom']),terms=' / '.join(r['ranked_terms'][:4]),
            stl=float(r['stl_gain_given_source']),source=float(r['source_gain_given_stl']),transfer=float(r['stl_transfer_mean']),
            place=float(r['place_repeatability_gap_fold2']),pairs=int(r['supported_source_pairs_fold2'])))
    data=json.dumps(records).replace('NaN','null').replace('</','<\\/')
    page='''<!doctype html><html><head><meta charset="utf-8"><title>Atom landscape anchors</title><style>body{font:16px/1.5 system-ui;max-width:1250px;margin:30px auto;padding:20px;background:#f5f3ec;color:#17382b}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px;border-bottom:1px solid #ccc}input,select{font-size:16px;padding:9px}.note{padding:14px;background:#eee3c9}</style></head><body><h1>External context and capture evidence</h1><p>All 32,768 atoms. No DINO.txt predictor and no STL-based eligibility rule.</p><p class="note">STL gain asks whether type context adds prediction beyond source on held-out places. Source gain asks the reverse. Transfer tests the context profile in an omitted source. Place gap compares same-place, different-source firing with different places matched on STL. Each is corroboration; none proves that an atom depicts landscape. Shared and unsupported features remain eligible.</p><p><a href="../index.html">Full atom catalogue</a> · <a href="summary.json">Measurement summary</a></p><input id="q" placeholder="Atom or displayed measured terms" oninput="draw()"><select id="sort" onchange="draw()"><option value="place">Place repeatability gap</option><option value="stl">STL gain within source</option><option value="transfer">STL transfer across sources</option><option value="source">Source gain within STL</option></select><p id="count"></p><table><thead><tr><th>Atom / measured terms</th><th>STL gain</th><th>Source gain</th><th>Transfer</th><th>Place gap</th><th>Pairs</th></tr></thead><tbody id="rows"></tbody></table><script>const data='''+data+''';function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function num(v){return v===null?'unsupported':v.toFixed(4)}function draw(){const q=document.getElementById('q').value.toLowerCase(),sort=document.getElementById('sort').value;const a=data.filter(x=>(x.atom+' '+x.terms).toLowerCase().includes(q)).sort((a,b)=>(b[sort]??-Infinity)-(a[sort]??-Infinity));document.getElementById('count').textContent=a.length+' atoms; showing first 200';document.getElementById('rows').innerHTML=a.slice(0,200).map(x=>`<tr><td>${x.atom} · ${esc(x.terms)}</td><td>${num(x.stl)}</td><td>${num(x.source)}</td><td>${num(x.transfer)}</td><td>${num(x.place)}</td><td>${x.pairs}</td></tr>`).join('')}draw();</script></body></html>'''
    (OUT/'index.html').write_text(page)

def run(workers,limit):
    rootkey=prepare();batches=json.loads((G.ROOT/'batches.json').read_text());(OUT/'parts').mkdir(exist_ok=True)
    tasks=[(b,inv,rootkey) for b,inv in enumerate(batches) if limit is None or b<limit];totals=dict(frames=0,valid_frames=0,reference_frames=0,batches=0);t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(worker,t) for t in tasks]):
            for k,v in f.result().items():totals[k]+=v
            I.atomic_json(OUT/'progress.json',dict(counts=totals,total_batches=len(batches),elapsed_seconds=time.perf_counter()-t0));print(json.dumps(totals),flush=True)
    if len(tasks)==len(batches):reduce(rootkey)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','run']);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--limit',type=int);a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.stage=='battery':battery()
    elif a.stage=='prepare':prepare()
    else:run(a.workers,a.limit)
