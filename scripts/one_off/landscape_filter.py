#!/usr/bin/env python
"""Photograph-supervised regional evidence; see v2/landscape_filter_prereg.md."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import html
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
import index_landscape_signal as I
import landscape_filter_review as R

OUT=R.OUT
CLASSES=['landscape','capture_obstruction','appearance','non_landscape']
LABELS={'L':[1,0,0,0],'C':[0,1,0,0],'A':[0,0,1,0],'N':[0,0,0,1],
        'B':[1,0,1,0],'M':[1,1,0,0],'U':[-1,-1,-1,-1]}

def key():return I.digest([I.ident(__file__,True),I.ident(R.SPEC,True),I.ident(Path(I.__file__),True)])

def parse_grid(rows):
    assert len(rows)==8 and all(len(row)==8 for row in rows),'expected 8x8 labels'
    assert set(''.join(rows))<=set(LABELS),'unknown label character'
    return np.array([LABELS[c] for c in ''.join(rows)],np.int8)

def image_weights(groups):
    _,iv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/counts[iv];return w/w.mean()

def metrics(y,score,groups,threshold):
    known=y>=0;y=y[known];score=score[known];groups=groups[known]
    take=score>=threshold;tp=take&(y==1);unique=np.unique(groups)
    if not len(unique):return {'selected_cells':0,'selected_images':0,'precision':None,'recall':None,'precision_low':None,'precision_high':None,'coverage':0.}
    totals=np.array([[int(tp[groups==g].sum()),int(take[groups==g].sum())] for g in unique])
    rng=np.random.default_rng(R.SEED);draw=rng.integers(0,len(unique),(1000,len(unique)))
    bs=totals[draw].sum(axis=1);ratio=bs[bs[:,1]>0,0]/bs[bs[:,1]>0,1]
    return dict(selected_cells=int(take.sum()),selected_images=int((totals[:,1]>0).sum()),
                precision=float(tp.sum()/take.sum()) if take.any() else None,
                recall=float(tp.sum()/(y==1).sum()) if (y==1).any() else None,
                precision_low=float(np.quantile(ratio,.025)) if len(ratio) else None,
                precision_high=float(np.quantile(ratio,.975)) if len(ratio) else None,
                coverage=float(take.mean()) if len(take) else 0.)

def enough(m):
    return m['selected_cells']>=32 and m['selected_images']>=5 and m['precision_low'] is not None and m['precision_low']>=.8

def choose_threshold(y,s,g):
    trials=[dict(threshold=t,**metrics(y,s,g,t)) for t in [.5,.6,.7,.8,.9,.95]]
    accepted=[t['threshold'] for t in trials if enough(t)]
    return (accepted[0] if accepted else None),trials

@njit(cache=True)
def score_sparse(ip,ix,v,norms,valid,weights,bias):
    n=len(valid);out=np.full((n,64,4),np.nan,np.float32);good=np.zeros((n,64),np.bool_)
    for f in range(n):
        if not valid[f]:continue
        for r in range(64):
            row=f*64+r
            if not np.isfinite(norms[row]) or norms[row]<=0:continue
            good[f,r]=True
            for c in range(4):
                z=bias[c]
                for j in range(ip[row],ip[row+1]):z+=v[j]*weights[ix[j],c]
                out[f,r,c]=1./(1.+np.exp(-max(-80.,min(80.,z))))
    return out,good

def aggregate(scores,valid,thresholds):
    n=len(scores);counts=valid.sum(axis=1);den=np.maximum(counts,1)
    mean=np.nansum(scores,axis=1)/den[:,None];mean[counts==0]=np.nan
    support=np.zeros_like(scores,dtype=bool)
    for c,t in enumerate(thresholds):
        if np.isfinite(t):support[:,:,c]=(scores[:,:,c]>=t)&valid
    fractions=support.sum(axis=1)/den[:,None];fractions[counts==0]=np.nan
    unresolved=((~support.any(axis=2))&valid).sum(axis=1)/den;unresolved[counts==0]=np.nan
    return counts,mean,fractions,unresolved

def battery():
    import tempfile
    tests=[]
    def yes(name,v):assert v,name;tests.append(name)
    rng=np.random.default_rng(73);z=rng.random((128,7),dtype=np.float32);z[z<.6]=0
    dec=rng.normal(size=(7,5)).astype(np.float32);coef=rng.normal(size=(5,4)).astype(np.float32);bias=rng.normal(size=4).astype(np.float32)
    weights=dec@coef;csr=sparse.csr_matrix(z);norm=np.ones(128,np.float32)
    out,valid=score_sparse(csr.indptr,csr.indices,csr.data,norm,np.ones(2,np.bool_),weights,bias)
    yes('decoder to atom projection',np.allclose(z@dec@coef,z@weights,atol=2e-6))
    yes('dense sparse sigmoid agreement',np.allclose(out.reshape(-1,4),expit(z@dec@coef+bias),atol=2e-6))
    oo,vv=score_sparse(csr.indptr,csr.indices,csr.data,norm,np.array([False,True]),weights,bias)
    yes('missing decode bias masked',np.isnan(oo[0]).all() and not vv[0].any())
    norm[[0,63]]=0;norm[64]=np.nan
    oo,vv=score_sparse(csr.indptr,csr.indices,csr.data,norm,np.ones(2,np.bool_),weights,bias)
    yes('invalid norms masked at corners',not vv[0,0] and not vv[0,63] and not vv[1,0] and vv[1,63])
    cut=csr[64:];co,cv=score_sparse(cut.indptr,cut.indices,cut.data,norm[64:],np.ones(1,np.bool_),weights,bias)
    yes('chunk invariance',np.array_equal(co[0],oo[1],equal_nan=True))
    lab=parse_grid(['LBMCANUU']*8)
    yes('appearance overlap retained',np.array_equal(lab[1],[1,0,1,0]))
    yes('capture overlap retained',np.array_equal(lab[2],[1,1,0,0]))
    yes('unknown exclusion',np.sum(lab[:,0]<0)==16)
    groups=np.array([0,0,0,1]);w=image_weights(groups)
    yes('equal image weight',np.isclose(w[:3].sum(),w[3]))
    empty=metrics(np.full(12,-1),np.ones(12),np.arange(12),.5)
    yes('all unknown is unsupported',empty['selected_cells']==0 and not enough(empty))
    m=metrics(np.ones(60),np.ones(60),np.repeat(np.arange(6),10),.5)
    yes('perfect qualified operating point',enough(m) and m['precision_low']==1)
    yes('correlated cells do not count as images',not enough(metrics(np.ones(60),np.ones(60),np.zeros(60),.5)))
    t,trials=choose_threshold(np.zeros(60),np.ones(60),np.repeat(np.arange(6),10))
    yes('failed calibration yields no threshold',t is None)
    yes('cluster bootstrap deterministic',m==metrics(np.ones(60),np.ones(60),np.repeat(np.arange(6),10),.5))
    t,_=choose_threshold(np.ones(60),np.ones(60),np.repeat(np.arange(6),10));yes('lowest passing fixed threshold',t==.5)
    counts,means,fractions,u=aggregate(oo,vv,np.array([.5,np.nan,np.nan,np.nan]))
    yes('unsupported class never asserted',np.all(fractions[:,1:]==0))
    yes('unresolved is complement of any qualified support',np.allclose(u+fractions[:,0],1))
    bad=oo.copy();bad[0]=np.nan;vb=vv.copy();vb[0]=False
    cc,mm,ff,uu=aggregate(bad,vb,np.zeros(4));yes('missing frame summaries stay missing',cc[0]==0 and np.isnan(mm[0]).all() and np.isnan(uu[0]))
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'p';p.write_text('a');receipt=Path(temp)/'r.json';I.receipt(receipt,'a',[p]);yes('receipt accepts exact product',I.check_receipt(receipt,'a'))
        p.write_text('b')
        try:I.check_receipt(receipt,'a')
        except AssertionError:tests.append('changed output refused')
        else:raise AssertionError('output drift accepted')
    I.atomic_json(OUT/'filter_certificate.json',dict(key=key(),status='PASS',checks=len(tests),tests=tests));print(f'Filter battery PASS {len(tests)}',flush=True)

def fit():
    cert=json.loads((OUT/'filter_certificate.json').read_text());assert cert['key']==key() and cert['status']=='PASS'
    reference=json.loads((OUT/'reference.complete.json').read_text());assert I.check_receipt(OUT/'reference.complete.json',reference['key'])
    labels_path=OUT/'labels.json';labels=json.loads(labels_path.read_text());d=pd.read_parquet(OUT/'reference.parquet').sort_values('review_id');R.verify_splits(d)
    rootkey=I.digest([key(),I.ident(OUT/'reference.complete.json',True),I.ident(labels_path,True),I.ident(I.DICT/'atoms.npy',True)])
    if I.check_receipt(OUT/'model.done.json',rootkey):return
    assert set(labels['images'])==set(map(str,d.review_id)),'every reference image must be assessed'
    zs=[];ys=[];valids=[]
    for r in d.itertuples():
        lab=labels['images'][str(r.review_id)];assert int(lab['global_index'])==r.global_index
        zs.append(sparse.load_npz(OUT/'features'/f'{r.review_id:03d}.npz'))
        ys.append(parse_grid(lab['grid']))
        valids.append(json.loads((OUT/'features'/f'{r.review_id:03d}.json').read_text())['valid'])
    z=sparse.vstack(zs,format='csr');y=np.concatenate(ys);valid=np.concatenate(valids);y[~valid]=-1
    decoder=np.load(I.DICT/'atoms.npy');assert decoder.shape==(I.M,1024)
    x=np.asarray(z@decoder);groups=np.repeat(d.review_id.to_numpy(),64)
    roles=np.repeat(d.role.to_numpy(),64);sources=np.repeat(d.source.to_numpy(),64);arms=np.repeat(d.arm.to_numpy(),64)
    train=(roles=='train')&(y[:,0]>=0);cal=(roles=='calibration')&(y[:,0]>=0)
    test=(roles=='test')&(arms=='reference')&(~np.isin(sources,list(R.HELD)))&(y[:,0]>=0)
    held=(roles=='test')&np.isin(sources,list(R.HELD))&(arms=='reference')&(y[:,0]>=0)
    boundary=(roles=='test')&(arms=='boundary')&(y[:,0]>=0)
    assert not set(groups[train])&set(groups[cal]) and not set(groups[train])&set(groups[test|held|boundary])
    model_coef=[];model_bias=[];all_scores=[];report={};thresholds=[]
    for c,name in enumerate(CLASSES):
        assert len(np.unique(y[train,c]))==2,f'no training contrast for {name}'
        model=LogisticRegression(C=10.,solver='lbfgs',max_iter=2000,random_state=R.SEED)
        model.fit(x[train],y[train,c],sample_weight=image_weights(groups[train]))
        assert model.n_iter_[0]<2000,'optimizer did not converge'
        score=expit(x@model.coef_[0]+model.intercept_[0]);all_scores.append(score)
        model_coef.append(model.coef_[0]);model_bias.append(model.intercept_[0])
        t,trials=choose_threshold(y[cal,c],score[cal],groups[cal]);operating=t if t is not None else .5
        checks={n:metrics(y[m,c],score[m],groups[m],operating) for n,m in [('ordinary_test',test),('unseen_source_test',held),('boundary_test',boundary)]}
        qualified=t is not None and enough(checks['ordinary_test'])
        thresholds.append(t if qualified else np.nan)
        report[name]=dict(calibration_threshold=t,qualified_for_ordinary_test=qualified,
                          comparison_threshold=operating,calibration_trials=trials,**checks,
                          per_source_test={s:metrics(y[mask,c],score[mask],groups[mask],operating) for s in sorted(set(d.source)) if (mask:=((roles=='test')&(sources==s)&(y[:,c]>=0))).any()})
    coef=np.asarray(model_coef).T;bias=np.asarray(model_bias);weights=decoder@coef
    scores=np.stack(all_scores,axis=1).reshape(len(d),64,4).astype(np.float32)
    assert np.allclose(expit(z@weights+bias),scores.reshape(-1,4),atol=2e-6),'projection changed predictions'
    thresholds=np.asarray(thresholds,np.float32)
    mp=OUT/'model.npz';I.atomic_npz(mp,weights=weights.astype(np.float32),bias=bias.astype(np.float32),thresholds=thresholds,decoder_coef=coef.astype(np.float32))
    vp=OUT/'validation.json';I.atomic_json(vp,dict(status='first-generation photographic reference; single assistant annotations',
        training_images=int(d.role.eq('train').sum()),calibration_images=int(d.role.eq('calibration').sum()),test_images=int(d.role.eq('test').sum()),
        training_known_regions=int(train.sum()),test_known_regions=int((test|held|boundary).sum()),classes=report,
        held_out_sources=sorted(R.HELD),automatic_image_rejection=False,probability_calibration=False))
    rp=OUT/'reference_scores.npz';I.atomic_npz(rp,scores=scores,valid=valid.reshape(len(d),64),labels=y.reshape(len(d),64,4),review_id=d.review_id.to_numpy())
    support=np.asarray((z[train]>0).sum(axis=0)).ravel()
    aa=pd.DataFrame({'atom':np.arange(I.M),'training_regions_present':support})
    for c,name in enumerate(CLASSES):aa[name+'_contribution']=weights[:,c]
    aa['status']='learned linear contribution; atom meaning not individually validated'
    ap=OUT/'atom_contributions.parquet';I.atomic_parquet(ap,pa.Table.from_pandas(aa,preserve_index=False))
    I.receipt(OUT/'model.done.json',rootkey,[mp,vp,rp,ap],labels=I.ident(labels_path,True),dictionary=I.ident(I.DICT/'atoms.npy',True))
    publish();print(json.dumps({name:{'threshold':r['calibration_threshold'],'qualified':r['qualified_for_ordinary_test'],'test_precision':r['ordinary_test']['precision']} for name,r in report.items()}),flush=True)

def worker(task):
    inv,rootkey=task;stem=inv['stem'];k=I.digest([rootkey,inv]);done=OUT/'parts'/(stem+'.done.json')
    if I.check_receipt(done,k):return json.loads(done.read_text())['counts']
    for path,identity in inv['inputs'].items():assert I.ident(path,'sha256' in identity)==identity,f'input drift {path}'
    gi=np.load(I.CODES/(stem+'.global_index.npy'))
    I.check_rows(gi,np.load(I.OUT/'native_shard.npy',mmap_mode='r'),np.load(I.OUT/'native_local.npy',mmap_mode='r'),inv['shard'])
    with np.load(I.CODES/(stem+'.codes.npz')) as z:
        ip=z['indptr'];ix=z['indices'];values=z['data'].astype(np.float32);shape=z['shape']
    assert np.array_equal(shape,[len(gi)*64,I.M]) and ip[-1]==len(values)==len(ix)
    assert (np.diff(ip)>=0).all() and (ix>=0).all() and (ix<I.M).all() and np.isfinite(values).all()
    norms=np.load(I.CODES/(stem+'.norms.npy'));decoded=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r')[gi]
    with np.load(OUT/'model.npz') as model:weights=model['weights'];bias=model['bias'];thresholds=model['thresholds']
    scores,valid=score_sparse(ip,ix,values,norms,decoded,weights,bias)
    counts,mean,fractions,unresolved=aggregate(scores,valid,thresholds)
    grid_path=OUT/'parts'/(stem+'.grids.npz');I.atomic_npz(grid_path,global_index=gi,scores=scores.astype(np.float16),valid=valid)
    frame=pd.DataFrame({'global_index':gi,'patch_decode_valid':decoded,'valid_regions':counts,'unresolved_fraction':unresolved.astype(np.float32)})
    for c,name in enumerate(CLASSES):
        frame[name+'_score']=mean[:,c].astype(np.float32);frame[name+'_supported_fraction']=fractions[:,c].astype(np.float32)
    fp=OUT/'parts'/(stem+'.frames.parquet');I.atomic_parquet(fp,pa.Table.from_pandas(frame,preserve_index=False))
    cc=dict(frames=len(gi),decoded=int(decoded.sum()),valid_frames=int((counts>0).sum()),valid_regions=int(counts.sum()),shards=1)
    I.receipt(done,k,[grid_path,fp],counts=cc);return cc

def scan(workers,limit):
    cert=json.loads((OUT/'filter_certificate.json').read_text());assert cert['key']==key() and cert['status']=='PASS'
    model=json.loads((OUT/'model.done.json').read_text());assert I.check_receipt(OUT/'model.done.json',model['key'])
    assert model['labels']==I.ident(OUT/'labels.json',True) and model['dictionary']==I.ident(I.DICT/'atoms.npy',True)
    rootkey=I.digest([key(),I.ident(OUT/'model.done.json',True),I.ident(I.OUT/'prepare.done.json',True)])
    inventory=json.loads((I.OUT/'inventory.json').read_text());(OUT/'parts').mkdir(exist_ok=True)
    selected=inventory if limit is None else inventory[:limit];totals=dict(frames=0,decoded=0,valid_frames=0,valid_regions=0,shards=0)
    t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(worker,(inv,rootkey)) for inv in selected]):
            for k,v in f.result().items():totals[k]+=v
            I.atomic_json(OUT/'progress.json',dict(counts=totals,total_shards=len(inventory),elapsed_seconds=time.perf_counter()-t0))
            if totals['shards']%20==0:print(json.dumps(totals),flush=True)
    if len(selected)==len(inventory):
        assert totals['frames']==I.N
        I.receipt(OUT/'complete.json',rootkey,[OUT/'parts'/(i['stem']+'.done.json') for i in inventory],counts=totals)
    print(json.dumps(dict(complete=len(selected)==len(inventory),**totals)),flush=True)

def publish():
    d=pd.read_parquet(OUT/'reference.parquet').sort_values('review_id');lab=json.loads((OUT/'labels.json').read_text())['images']
    with np.load(OUT/'reference_scores.npz') as z:scores=z['scores']
    report=json.loads((OUT/'validation.json').read_text());cards=[]
    for j,r in enumerate(d.itertuples()):
        values=np.round(scores[j],4).tolist();note=html.escape(lab[str(r.review_id)]['note'])
        cards.append(f'<article><h3>Image {r.review_id:03d} · {r.source} · {r.role}</h3><div class="photo"><img loading="lazy" src="images/{r.review_id:03d}.jpg"><canvas width="518" height="518" data-values=\'{json.dumps(values)}\'></canvas></div><p>{note}</p><p>{r.arm} · native row {r.global_index}</p></article>')
    table=''.join(f'<tr><td>{name}</td><td>{r["calibration_threshold"]}</td><td>{r["qualified_for_ordinary_test"]}</td><td>{r["ordinary_test"]["precision"]}</td><td>{r["unseen_source_test"]["precision"]}</td></tr>' for name,r in report['classes'].items())
    page='''<!doctype html><html><head><meta charset="utf-8"><title>Landscape filter: first photographic reference</title><style>body{font:16px/1.5 system-ui;background:#f5f3ec;color:#193a31;max-width:1300px;margin:30px auto;padding:20px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}article{background:white;padding:16px}.photo{position:relative}img{display:block;width:100%}canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}td,th{padding:10px;text-align:left;border-bottom:1px solid #ccc}select{font-size:16px;padding:8px}.note{background:#eee3c9;padding:16px}</style></head><body><h1>Landscape evidence at image and region level</h1><p class="note">First supervised version. Coarse 8×8 support, single-assistant photographic labels, no automatic image deletion. Atom weights are learned contributions, not 32,768 validated meanings. Unsupported operating thresholds remain unavailable; continuous scores are exploratory evidence, not calibrated probabilities.</p><p><a href="validation.json">Frozen validation record</a> · <a href="progress.json">Corpus scoring progress</a></p><table><tr><th>Component</th><th>Calibration threshold</th><th>Ordinary test qualified</th><th>Test precision</th><th>Unseen-source precision</th></tr>'''+table+'''</table><p>Overlay <select id="component" onchange="draw()"><option value="-1">Photographs</option><option value="0">Landscape</option><option value="1">Capture / obstruction</option><option value="2">Appearance</option><option value="3">Non-landscape</option></select></p><div class="cards">'''+''.join(cards)+'''</div><script>function draw(){const c=Number(document.getElementById('component').value);document.querySelectorAll('canvas').forEach(el=>{const ctx=el.getContext('2d');ctx.clearRect(0,0,518,518);if(c<0)return;const v=JSON.parse(el.dataset.values);v.forEach((row,i)=>{ctx.fillStyle='rgba(240,65,20,'+(0.7*row[c])+')';ctx.fillRect(i%8*64.75,Math.floor(i/8)*64.75,64.75,64.75)})})}draw();</script></body></html>'''
    (OUT/'index.html').write_text(page)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','fit','scan','publish']);ap.add_argument('--workers',type=int,default=6);ap.add_argument('--limit',type=int);a=ap.parse_args()
    if a.stage=='battery':battery()
    elif a.stage=='fit':fit()
    elif a.stage=='scan':scan(a.workers,a.limit)
    else:publish()
