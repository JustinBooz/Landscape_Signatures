"""Checkpointed CLI. Run: python -m explanatory_axes.cli --help (from graph_pipeline)."""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
from importlib.metadata import version
import time

import numpy as np
import scipy
from scipy import sparse
from .core import (Moments, GroupMoments, require, block_split, group_weights,
                   eigensystem, coverage_curve, ranks_at, term_loadings, varimax,
                   canonicalize, weighted_quantile, pole_reading, ridge_peer)

REPO=Path(__file__).resolve().parents[2]
SPEC=REPO/'v2/dino_explanatory_axes_prereg.md'
BATTERY=REPO/'graph_pipeline/outputs_synthetic/dino_explanatory_axes'
DEFAULT_OUT=REPO/'graph_pipeline/outputs_v2_7b/explanatory_axes_20260923'


def log(message):
    print(f'[explanatory-axes {time.strftime("%m-%d %H:%M:%S")}] {message}',flush=True)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    if isinstance(value,np.ndarray): return clean(value.tolist())
    if isinstance(value,np.generic): return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    return value


def digest(value):
    return hashlib.sha256(json.dumps(clean(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'w') as f: json.dump(clean(value),f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_npz(path,**arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f: np.savez(f,**arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_npy(path,array):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f: np.save(f,array,allow_pickle=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def identity(path,full=True):
    path=Path(path).resolve(); st=path.stat()
    x={'path':str(path),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
    if full: x['sha256']=sha(path)
    return x


def runtime_identity():
    return {'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
            'pandas':version('pandas'),'pyarrow':version('pyarrow')}


def instrument_identity():
    files=sorted(Path(__file__).parent.glob('*.py'))+[SPEC,REPO/'scripts/one_off/_run_dino_explanatory_axes.sh']
    return digest({'files':{str(p.relative_to(REPO)):sha(p) for p in files},'runtime':runtime_identity()})


def certificate():
    path=BATTERY/'CERTIFIED.json'
    require(path.exists(),'battery certificate absent; run battery first')
    value=json.loads(path.read_text())
    require(value.get('instrument')==instrument_identity() and value.get('passed') is True,'stale/failed battery certificate')
    return value


@contextlib.contextmanager
def output_lock(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)


def receipt(out,stage,key,products=None):
    path=Path(out)/(stage+'.done.json')
    if products is None:
        if not path.exists(): return False
        r=json.loads(path.read_text())
        require(r['key']==key,'stale '+stage+' generation; choose a new output directory')
        for p, expected in r['products'].items(): require(identity(p)==expected,'changed output '+p)
        return True
    bundle=Path(out)/'input/bundle.json'
    parents=[]
    if stage=='fit':parents=['stats']
    elif stage.startswith('semantic_k'):parents=['fit','snapshot']
    elif stage.startswith(('scales_k','peer_')):parents=['semantic_k'+stage.rsplit('k',1)[1]]
    atomic_json(path,{'key':key,'instrument':instrument_identity(),
        'bundle':identity(bundle) if bundle.exists() else None,
        'parents':{p:sha(Path(out)/(p+'.done.json')) for p in parents},
        'products':{str(Path(p).resolve()):identity(p) for p in products},'completed':time.time()})


def require_stage(out,stage):
    path=Path(out)/(stage+'.done.json')
    require(path.exists(),'missing completed upstream stage '+stage)
    r=json.loads(path.read_text())
    require(r['instrument']==instrument_identity(),'upstream instrument changed '+stage)
    bundle=Path(out)/'input/bundle.json'
    require(r.get('bundle')==identity(bundle),'upstream bundle changed '+stage)
    for parent,expected in r.get('parents',{}).items():
        require(sha(Path(out)/(parent+'.done.json'))==expected,'upstream generation changed '+parent)
        require_stage(out,parent)
    receipt(out,stage,r['key'])


def open_embeddings(source):
    p=Path(source['path']); shape=tuple(source['shape']); dtype=np.dtype(source['dtype'])
    require(len(shape)==2 and min(shape)>0 and dtype.kind=='f','invalid embedding shape/dtype')
    if source.get('format')=='npy':
        a=np.load(p,mmap_mode='r',allow_pickle=False)
        require(a.shape==shape and a.dtype==dtype,'npy shape/dtype mismatch')
        return a
    require(p.stat().st_size==int(np.prod(shape))*dtype.itemsize,'truncated/oversized embedding file')
    return np.memmap(p,mode='r',shape=shape,dtype=dtype)


def write_bundle(out,source,rows,uids,xy,place,weighting='scene',provenance=None):
    """Portable input contract; also used by production adapter and end-to-end battery."""
    out=Path(out); rows=np.asarray(rows,np.int64);xy=np.asarray(xy,float);place=np.asarray(place)
    require(weighting in ('scene','frame','place'),'unknown weighting')
    require(rows.ndim==1 and len(rows)>0 and np.all(np.diff(rows)>0),'rows must be unique, increasing')
    require(rows[0]>=0 and rows[-1]<source['shape'][0],'row outside embedding')
    require(len(uids)==len(rows)==len(xy)==len(place),'bundle alignment mismatch')
    require(np.isfinite(xy).all() and (place>=0).all(),'invalid coordinates/place')
    require(len(set(uids))==len(uids),'duplicate image_uid')
    open_embeddings(source)
    weights=np.ones(len(rows)) if weighting=='frame' else group_weights(xy if weighting=='scene' else place)
    folds=block_split(xy)
    require(all(np.any(folds==f) for f in range(4)),'empty block split')
    arrays={'rows':rows,'uids':np.asarray(uids,dtype=str),'xy':xy,'place':place.astype(np.int64),'weights':weights,'folds':folds}
    out.mkdir(parents=True,exist_ok=True)
    for name,a in arrays.items(): atomic_npy(out/(name+'.npy'),a)
    meta={'source':source,'source_identity':identity(source['path'],full=False),
          'weighting':weighting,'provenance':provenance or {},'n_selected':len(rows),
          'arrays':{n:identity(out/(n+'.npy')) for n in arrays},'split_counts':np.bincount(folds,minlength=4).tolist(),
          'large_embedding_identity':'resolved path, size, mtime; not full content hash'}
    atomic_json(out/'bundle.json',meta)
    return meta


def load_bundle(out):
    out=Path(out); meta=json.loads((out/'bundle.json').read_text())
    require(identity(meta['source']['path'],full=False)==meta['source_identity'],'embedding source changed')
    arrays={}
    for n,expected in meta['arrays'].items():
        require(identity(expected['path'])==expected,'prepared array changed '+n)
        arrays[n]=np.load(expected['path'],mmap_mode='r',allow_pickle=False)
    return meta,arrays,open_embeddings(meta['source'])


def prepare(args):
    import pyarrow.parquet as pq
    import pandas as pd
    root=REPO/'graph_pipeline'/{'7b_v2':'outputs_v2_7b','vitl_v2':'outputs_v2_vitl','vitl_iso_v2':'outputs_v2_vitl_iso',
                               'vitl_rec_v2':'outputs_v2_vitl_rec','vitl_lo_v2':'outputs_v2_vitl_lo',
                               'vitl_maskaware_regionmean_v2':'outputs_v2_vitl_maskaware_regionmean_geometry'}[args.variant]
    manifest=root/'manifest.parquet'; shape_path=root/'embeddings_normed_shape.json'
    marker=root/'V2_ALIGNMENT_ATTESTED.marker'
    selector=REPO/'graph_pipeline/outputs_v2_7b/interrogation/sae_train_selector.npy'
    selector_prov=selector.with_suffix('.provenance.json')
    cells=REPO/'v2/partition/frame_cell.npy'
    require(marker.exists(),'missing variant alignment attestation')
    shape=json.loads(shape_path.read_text()); require(shape.get('complete') is True,'incomplete native memmap')
    source={'path':str(root/'embeddings_normed.mmap'),'shape':shape['shape'],'dtype':shape['dtype'],'format':'raw','variant':args.variant}
    cols=['image_uid','lv95_easting','lv95_northing']
    man=pq.read_table(manifest,columns=cols).to_pandas()
    require(len(man)==shape['shape'][0],'manifest size mismatch')
    keep=np.load(selector); place=np.load(cells,mmap_mode='r')
    if args.variant!='7b_v2':
        # No positional inheritance, even though ViT-L currently follows 7B ordering.
        anchor=pq.read_table(REPO/'graph_pipeline/outputs_v2_7b/manifest.parquet',columns=['image_uid']).to_pandas().image_uid
        require(anchor.is_unique and man.image_uid.is_unique,'nonunique manifest UID')
        ix=pd.Index(anchor).get_indexer(man.image_uid)
        require((ix>=0).all(),'ViT-L UID coverage incomplete')
        keep=keep[ix];place=place[ix]
    xy=man[['lv95_easting','lv95_northing']].to_numpy()
    valid=np.isfinite(xy).all(1)&(place>=0)
    require(len(keep)==len(man),'selector length mismatch')
    rows=np.flatnonzero(keep&valid)
    # Exclude rows whose vector is zero in THIS view (2026-09-24): derived ViT-L views (the CLS gather and the isolated-signal
    # arms) carry zero rows for frames without a decoded patch stream; the inherited 7B selector does not know them. Recorded, never
    # silently included; `stats` still refuses any zero or non-finite selected vector.
    xs=open_embeddings(source);nz=np.ones(len(rows),bool)
    for s0 in range(0,len(rows),args.chunk*64):
        b=np.asarray(xs[rows[s0:s0+args.chunk*64]],np.float32);nz[s0:s0+len(b)]=np.isfinite(b).all(1)&(np.linalg.norm(b,axis=1)>0)
    excluded_zero=int((~nz).sum());rows=rows[nz]
    prov={'variant':args.variant,'manifest':identity(manifest),'shape':identity(shape_path),'alignment':identity(marker),
          'selector':identity(selector),'selector_provenance':identity(selector_prov),'partition':identity(cells),
          'excluded_by_selector':int((~keep).sum()),'invalid_selected_coordinates_or_place':int((keep&~valid).sum()),
          'excluded_zero_vectors_in_view':excluded_zero}
    key=digest({'instrument':instrument_identity(),'source':identity(source['path'],False),'provenance':prov,'weighting':args.weighting})
    if receipt(args.out,'prepare',key): log('prepare checkpoint verified');return
    write_bundle(Path(args.out)/'input',source,rows,man.image_uid.to_numpy()[rows],xy[rows],place[rows],args.weighting,prov)
    receipt(args.out,'prepare',key,[Path(args.out)/'input/bundle.json'])
    log(f'prepared {len(rows):,} rows; {args.weighting} weighting')


def stats(args):
    meta,a,x=load_bundle(Path(args.out)/'input');d=x.shape[1]
    key=digest({'instrument':instrument_identity(),'bundle':meta,'chunk':args.chunk})
    dest=Path(args.out)/'moments.npz';cp=Path(args.out)/'moments.checkpoint.npz'
    if receipt(args.out,'stats',key):log('stats checkpoint verified');return
    moments=[Moments(d) for _ in range(4)];start=0
    if cp.exists():
        with np.load(cp,allow_pickle=False) as z:
            require(str(z['key'])==key,'stale moments checkpoint')
            start=int(z['cursor']);moments=[Moments.restore(z,f'f{i}_') for i in range(4)]
    t=time.perf_counter()
    for s in range(start,len(a['rows']),args.chunk):
        stop=min(s+args.chunk,len(a['rows']));b=np.asarray(x[a['rows'][s:stop]],np.float64)
        require(np.isfinite(b).all() and np.all(np.linalg.norm(b,axis=1)>0),'invalid selected vectors')
        f=a['folds'][s:stop];w=a['weights'][s:stop]
        for j in range(4):
            mask=f==j
            if mask.any():moments[j].update(b[mask],w[mask])
        if stop==len(a['rows']) or (stop-start)//args.chunk%args.checkpoint_chunks==0:
            values={'key':np.array(key),'cursor':np.array(stop)}
            for j,m in enumerate(moments):values.update(m.arrays(f'f{j}_'))
            atomic_npz(cp,**values)
            elapsed=time.perf_counter()-t; rate=(stop-start)/max(elapsed,1e-9)
            log(f'moments {stop:,}/{len(a["rows"]):,}, {rate:.1f} rows/s, remaining {(len(a["rows"])-stop)/max(rate,1):.0f}s')
    # cp remains a resumable copy, final receipt only after complete output.
    values={'key':np.array(key),'cursor':np.array(len(a['rows']))}
    for j,m in enumerate(moments):values.update(m.arrays(f'f{j}_'))
    atomic_npz(dest,**values);receipt(args.out,'stats',key,[dest])


def fit(args):
    load_bundle(Path(args.out)/'input');require_stage(args.out,'stats')
    path=Path(args.out)/'moments.npz'
    key=digest({'instrument':instrument_identity(),'moments':identity(path)})
    if receipt(args.out,'fit',key):log('fit checkpoint verified');return
    with np.load(path,allow_pickle=False) as z: ms=[Moments.restore(z,f'f{i}_') for i in range(4)]
    train=Moments(len(ms[0].mean)).merge(ms[0]).merge(ms[1])
    log('full training eigenspectrum');lam,q=eigensystem(train)
    p=lam/lam.sum() if lam.sum()>1e-20 else np.zeros_like(lam)
    report={'n_train':train.count,'weight':train.weight,'effective_n':train.weight**2/train.weight2,
            'participation_ratio':1/float(p@p) if p@p>0 else None,
            'entropy_rank':float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))) if p.sum()>0 else None,
            'coverage':{},'half_stability':{}}
    for label,m in [('train',train),('validation',ms[2]),('test',ms[3])]:
        c=coverage_curve(train.mean,q,m)
        report['coverage'][label]={**c,'K_centred':ranks_at(c['centred']),'K_reconstruction':ranks_at(c['reconstruction'])}
    ranks=[k for k in (8,16,32,64,128,256) if k<=len(lam)]
    for h in (0,1):
        _,qh=eigensystem(ms[h])
        report['half_stability'][str(h)]={str(k):float(np.linalg.svd(q[:,:k].T@qh[:,:k],compute_uv=False).min()) for k in ranks}
    dest=Path(args.out)/'geometry.npz';rpath=Path(args.out)/'geometry.json'
    atomic_npz(dest,mean=train.mean,eigenvalues=lam,basis=q,train_cov=train.covariance(),
               validation_mean=ms[2].mean,validation_cov=ms[2].covariance(),test_mean=ms[3].mean,test_cov=ms[3].covariance())
    atomic_json(rpath,report);receipt(args.out,'fit',key,[dest,rpath]);log('geometry fit complete')


def snapshot(args):
    import pandas as pd
    meta,a,_=load_bundle(Path(args.out)/'input');cache=Path(args.cache)
    before=identity(cache);key=digest({'instrument':instrument_identity(),'bundle':meta,'cache':before})
    if receipt(args.out,'snapshot',key):log('snapshot checkpoint verified');return
    df=pd.read_parquet(cache,columns=['image_uid','model','terms'])
    require(identity(cache)==before,'caption cache changed during snapshot')
    index=pd.Index(a['uids']); require(index.is_unique,'duplicate selected UID')
    union={};models={}
    for uid,model,terms in df.itertuples(index=False,name=None):
        union.setdefault(uid,set()).update(str(t) for t in terms)
        models[model]=models.get(model,0)+1
    uids=sorted(union);pos=index.get_indexer(uids);ok=pos>=0
    uids=np.asarray(uids)[ok];pos=pos[ok];order=np.argsort(pos);uids=uids[order];pos=pos[order]
    require(len(pos)>0,'caption snapshot has no selected rows')
    terms=sorted(set().union(*(union[u] for u in uids)));tid={t:i for i,t in enumerate(terms)}
    indptr=[0];indices=[]
    for u in uids:indices.extend(sorted(tid[t] for t in union[u]));indptr.append(len(indices))
    p=sparse.csr_matrix((np.ones(len(indices),np.float32),np.asarray(indices),np.asarray(indptr)),shape=(len(uids),len(terms)))
    dest=Path(args.out)/'captions.npz'
    atomic_npz(dest,pos=pos,uids=uids,terms=np.asarray(terms),data=p.data,indices=p.indices,indptr=p.indptr,shape=np.array(p.shape))
    mp=Path(args.out)/'captions.json';atomic_json(mp,{'cache':before,'models':models,'n_caption_uids_in_selector':len(pos),
        'n_cache_uids':len(union),'n_terms':len(terms),'status':'frozen descriptive snapshot; incomplete corpus coverage'})
    receipt(args.out,'snapshot',key,[dest,mp]);log(f'snapshot {len(pos):,} images, {len(terms):,} verbatim terms')


def project(x,rows,mean,q,chunk=4096):
    y=np.empty((len(rows),q.shape[1]),np.float64)
    for s in range(0,len(rows),chunk):y[s:s+chunk]=(np.asarray(x[rows[s:s+chunk]],np.float64)-mean)@q
    return y


def terms_overlap(a,b):
    vals=[]
    for x,y in zip(a,b):
        for side in ('positive','negative'):
            sx={v['term'] for v in x.get('poles',{}).get(side,{}).get('terms',[])}
            sy={v['term'] for v in y.get('poles',{}).get(side,{}).get('terms',[])}
            vals.append({'axis':x['axis'],'pole':side,'shared':sorted(sx&sy),
                         'jaccard':len(sx&sy)/len(sx|sy) if sx|sy else None})
    return vals


def semantic(args):
    meta,a,x=load_bundle(Path(args.out)/'input');gpath=Path(args.out)/'geometry.npz';cpath=Path(args.out)/'captions.npz'
    for stage in ('stats','fit','snapshot'):require_stage(args.out,stage)
    with np.load(cpath,allow_pickle=False) as z:
        pos=z['pos'];uids=z['uids'];terms=z['terms'];p=sparse.csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
    with np.load(gpath,allow_pickle=False) as g:
        q=g['basis'];mu=g['mean'];cov=g['train_cov'];lam=g['eigenvalues']
    folds=a['folds'][pos];w=a['weights'][pos];tr=folds<2
    ranks=[int(k) for k in args.ranks.split(',')]
    require(all(1<=k<=q.shape[1] for k in ranks),'semantic rank outside dimension')
    require(all(lam[k-1]>max(lam[0]*1e-12,1e-15) for k in ranks),'semantic rank enters null eigenspace')
    scores=project(x,a['rows'][pos],mu,q[:,:max(ranks)],args.chunk)
    for k in ranks:
        stage=f'semantic_k{k}';key=digest({'instrument':instrument_identity(),'bundle':meta,'geometry':identity(gpath),
            'captions':identity(cpath),'rank':k,'min_count':args.min_count,'starts':args.starts})
        if receipt(args.out,stage,key):log(f'{stage} checkpoint verified');continue
        loadings,eligible=term_loadings(scores[tr,:k],p[tr],w[tr],args.min_count)
        r,rot_report=varimax(loadings,starts=args.starts)
        qr,signs=canonicalize(q[:,:k]@r);r=r*signs
        require(np.allclose(qr.T@qr,np.eye(k),atol=1e-9),'rotation lost orthogonality')
        # Frobenius projector distance using small cross-Gram, no D×D projector.
        span_error=float(np.linalg.norm(q[:,:k].T@qr-r))
        require(span_error<1e-8,'rotation changed span')
        terms_k=terms[eligible];pk=p[:,eligible]
        reports={'rank':k,'rotation':rot_report,'span_error':span_error,'eligible_terms':len(terms_k),
            'interpretation':'descriptive held-out term rankings; not validated names','frames':{}}
        dest=Path(args.out)/f'axes_k{k}.npz'
        arrays={'mean':mu,'basis':qr,'rotation':r,'pca_basis':q[:,:k],'eligible_terms':terms_k}
        for name,y,basis in [('pca',scores[:,:k],q[:,:k]),('semantic',scores[:,:k]@r,qr)]:
            th=weighted_quantile(y[tr],w[tr]);sc=basis.T@cov@basis
            sd=np.sqrt(np.maximum(np.diag(sc),1e-30));corr=sc/sd[:,None]/sd[None,:]
            rep={'thresholds':th,'train_axis_variance':np.diag(sc),'score_correlation':corr,'poles':{}}
            for label,mask in [('train',tr),('validation',folds==2),('test',folds==3)]:
                rep['poles'][label]=pole_reading(y[mask],pk[mask],terms_k,th,w[mask],uids[mask])
            rep['test_term_overlap']=terms_overlap(rep['poles']['train'],rep['poles']['test'])
            reports['frames'][name]=rep
        # Refit caption rotations on each training half in the SAME frozen PCA span.
        # This measures orientation sensitivity; geometry-half stability is in geometry.json.
        reports['rotation_half_stability']={}
        for h in (0,1):
            mask=folds==h
            try:
                lh,eh=term_loadings(scores[mask,:k],p[mask],w[mask],args.min_count)
                rh,_=varimax(lh,starts=args.starts); match=np.abs(r.T@rh)
                from scipy.optimize import linear_sum_assignment
                ii,jj=linear_sum_assignment(-match)
                reports['rotation_half_stability'][str(h)]={'matched_cosines':match[ii,jj],
                    'eligible_terms':int(eh.sum()),'scope':'orientation conditional on full training PCA span'}
            except ValueError as e: reports['rotation_half_stability'][str(h)]={'status':'underpowered','reason':str(e)}
        atomic_npz(dest,**arrays);jp=Path(args.out)/f'axes_k{k}.json';atomic_json(jp,reports)
        md=Path(args.out)/f'axes_k{k}.md';lines=[f'# DINO explanatory axes, K={k}', '',
            'Training-derived semantic orientation; test poles below are descriptive measured terms.','',
            '| Axis | Positive test pole | Negative test pole | Test support + / − |','|---|---|---|---|']
        for ax in reports['frames']['semantic']['poles']['test']:
            def words(side):return ' · '.join(t['term'].replace('|','\\|') for t in ax.get('poles',{}).get(side,{}).get('terms',[])) or 'underpowered / no positive contrast'
            lines.append(f"| {ax['axis']} | {words('positive')} | {words('negative')} | {ax['high_n']} / {ax['low_n']} |")
        md.write_text('\n'.join(lines)+'\n');receipt(args.out,stage,key,[dest,jp,md]);log(stage+' complete')


def scales(args):
    meta,a,x=load_bundle(Path(args.out)/'input');frame=Path(args.out)/f'axes_k{args.rank}.npz'
    for stage in ('stats','fit',f'semantic_k{args.rank}'):require_stage(args.out,stage)
    supports=[int(s) for s in args.supports.split(',')]
    require(all(s>0 for s in supports),'nonpositive spatial support')
    key=digest({'instrument':instrument_identity(),'bundle':meta,'frame':identity(frame),'supports':supports,'chunk':args.chunk})
    stage=f'scales_k{args.rank}'
    if receipt(args.out,stage,key):log('scales checkpoint verified');return
    with np.load(frame,allow_pickle=False) as z:q=z['basis'];mu=z['mean']
    groups={};moments={}
    for name,g in [('adaptive',a['place'])]+[(str(s)+'m',np.floor(a['xy']/s).astype(np.int64)) for s in supports]:
        unique,inv=np.unique(g,axis=0,return_inverse=True);groups[name]=inv;moments[name]=GroupMoments(len(unique),len(q.T))
    cp=Path(args.out)/(stage+'.checkpoint.npz');start=0
    if cp.exists():
        with np.load(cp,allow_pickle=False) as z:
            require(str(z['key'])==key,'stale scale checkpoint');start=int(z['cursor'])
            for name,m in moments.items():
                for field in ('w','w2','n','s','ss'):setattr(m,field,z[name+'_'+field].copy())
    for s in range(start,len(a['rows']),args.chunk):
        sl=slice(s,s+args.chunk);y=(np.asarray(x[a['rows'][sl]],float)-mu)@q
        for name,m in moments.items():m.update(y,a['weights'][sl],groups[name][sl])
        stop=min(s+args.chunk,len(a['rows']))
        if stop==len(a['rows']) or (stop-start)//args.chunk%args.checkpoint_chunks==0:
            values={'key':np.array(key),'cursor':np.array(stop)}
            for name,m in moments.items():
                for field in ('w','w2','n','s','ss'):values[name+'_'+field]=getattr(m,field)
            atomic_npz(cp,**values);log(f'scales {stop:,}/{len(a["rows"]):,}')
    report={'rank':args.rank,'weighting':meta['weighting'],'status':'descriptive supports, no spatial significance test','scales':{}}
    for name,m in moments.items():
        r=m.report();require(np.allclose(r['total'],r['between']+r['within'],atol=1e-9),'variance decomposition failed')
        r['effective_n_quantiles']=np.quantile(r.pop('effective_n'),[0,.1,.5,.9,1]);report['scales'][name]=r
    dest=Path(args.out)/(stage+'.json');atomic_json(dest,report);receipt(args.out,stage,key,[dest])


def peer(args):
    import pyarrow.parquet as pq
    meta,a,x=load_bundle(Path(args.out)/'input');frame=Path(args.out)/f'axes_k{args.rank}.npz'
    for stage in ('stats','fit',f'semantic_k{args.rank}'):require_stage(args.out,stage)
    root=args.peer_root or REPO/'graph_pipeline'/dict(aim_v2='outputs_v2_aim',vjepa2_v2='outputs_v2_vjepa2',vitl_v2='outputs_v2_vitl')[args.peer]
    shape=json.loads((root/'embeddings_normed_shape.json').read_text());require(shape.get('complete') is True,'incomplete peer')
    require((root/'V2_ALIGNMENT_ATTESTED.marker').exists(),'peer alignment unattested')
    source={'path':str(root/'embeddings_normed.mmap'),'shape':shape['shape'],'dtype':shape['dtype'],'format':'raw'}
    provenance={str(p):identity(p,full=p.name!='embeddings_normed.mmap') for p in [root/'manifest.parquet',root/'embeddings_normed_shape.json',root/'V2_ALIGNMENT_ATTESTED.marker',Path(source['path'])]}
    stage=f'peer_{args.peer}_k{args.rank}';key=digest({'instrument':instrument_identity(),'bundle':meta,'frame':identity(frame),'peer':provenance,'n':args.peer_rows})
    if receipt(args.out,stage,key):log('peer checkpoint verified');return
    rng=np.random.default_rng(20260923);ix=np.sort(rng.choice(len(a['rows']),min(args.peer_rows,len(a['rows'])),replace=False))
    uids=a['uids'][ix];import pandas as pd
    pm=pq.read_table(root/'manifest.parquet',columns=['image_uid']).to_pandas().image_uid
    require(len(pm)==shape['shape'][0],'peer manifest size mismatch')
    require(pm.is_unique,'duplicate peer UID');mapped=pd.Index(pm).get_indexer(uids);ok=mapped>=0
    ix=ix[ok];mapped=mapped[ok];px=open_embeddings(source)
    with np.load(frame,allow_pickle=False) as z:y=project(x,a['rows'][ix],z['mean'],z['basis'],args.chunk)
    xx=np.asarray(px[mapped],float)
    result=ridge_peer(xx,y,a['folds'][ix],a['weights'][ix]);result.update(peer=args.peer,n_joined=len(ix),n_requested=len(ok),
        scope='sampled post-discovery characterization; never gates DINO',sample_uid_sha256=digest(a['uids'][ix].tolist()))
    dest=Path(args.out)/(stage+'.json');atomic_json(dest,result);receipt(args.out,stage,key,[dest])


def benchmark(args):
    meta,a,x=load_bundle(Path(args.out)/'input');n=min(args.benchmark_rows,len(a['rows']))
    rows=a['rows'][:n];m=Moments(x.shape[1]);t=time.perf_counter()
    for s in range(0,n,args.chunk):m.update(x[rows[s:s+args.chunk]],a['weights'][s:s+args.chunk])
    sec=time.perf_counter()-t
    out={'n':n,'seconds':sec,'rows_per_second':n/sec,'single_weight_full_scan_seconds_linear':len(a['rows'])*sec/n,
         'scope':'prefix throughput only; excludes eigensolves, checkpoint I/O, rotation, further weighting runs and contention changes',
         'threads':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},'dimension':x.shape[1]}
    atomic_json(Path(args.out)/'benchmark.json',out);log(json.dumps(out))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['battery','prepare','benchmark','stats','fit','snapshot','semantic','scales','peer','status'])
    p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--variant',choices=['7b_v2','vitl_v2','vitl_iso_v2','vitl_rec_v2','vitl_lo_v2','vitl_maskaware_regionmean_v2'],default='7b_v2')
    p.add_argument('--weighting',choices=['scene','frame','place'],default='scene');p.add_argument('--chunk',type=int,default=4096)
    p.add_argument('--checkpoint-chunks',type=int,default=128);p.add_argument('--benchmark-rows',type=int,default=8192)
    p.add_argument('--cache',type=Path,default=REPO/'v2_data/caption_campaign/caption_terms_cache.parquet')
    p.add_argument('--ranks',default='16,32,64,128');p.add_argument('--min-count',type=int,default=50);p.add_argument('--starts',type=int,default=4)
    p.add_argument('--rank',type=int,default=64);p.add_argument('--supports',default='1000,2000,5000,10000,20000')
    p.add_argument('--peer',choices=['aim_v2','vjepa2_v2','vitl_v2'],default='vitl_v2');p.add_argument('--peer-rows',type=int,default=100000)
    p.add_argument('--peer-root',type=Path,help='explicit attested peer root (portable fixtures or relocated data)')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    require(args.chunk>0 and args.checkpoint_chunks>0 and args.min_count>0 and args.peer_rows>0 and args.benchmark_rows>0,'nonpositive CLI size')
    if args.stage=='battery':
        from .battery import run
        with output_lock(BATTERY):run()
        return
    if args.stage=='status':
        print(json.dumps({'certified':bool(certificate()),'output':str(args.out)},indent=2));return
    certificate()
    with output_lock(args.out):globals()[args.stage](args)


if __name__=='__main__': main()
