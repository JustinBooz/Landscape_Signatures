#!/usr/bin/env python3
"""Release 2026-09-27 §1: verbatim caption terms and their associations with the exact directions (image level:
rectangle / whole views; window level: linked 3x3 windows) and with atoms (window level). Names are measured
terms verbatim, ranked by lift, shown with a bootstrap interval, split-half agreement and source spread; no
threshold accepts or rejects a term. Modes: battery | terms | image-level | window-level | report"""
import argparse,json,os,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
CAMP=ROOT/'v2_data/caption_campaign/targeted'
STORES={'p1':CAMP/'release_20260927_p1','p2':CAMP/'release_20260927_p2','existing':CAMP/'exterior_v1_existing'}
OUT=G.OUT/'release_terms';GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
SCORES=Path('/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925')
R=int(os.environ.get('TERMS_R','256'));MIN_TOP=20;BOOT=200;SEED=20260927;EPS=0.5;MODEL='gemma4'

def lift_table(has,top,bot,blocks,rng,boot=BOOT):
    """has: (n_images x n_terms) bool; top/bot: bool masks; blocks: block id per image. Lift with a block-bootstrap
    interval, per term. Returns arrays (lift, lo, hi, n_top, n_bot)."""
    nt=has.shape[1];ct=has[top].sum(0);cb=has[bot].sum(0);Nt=max(top.sum(),1);Nb=max(bot.sum(),1)
    lift=((ct+EPS)/(Nt+2*EPS))/((cb+EPS)/(Nb+2*EPS))
    ub,inv=np.unique(blocks,return_inverse=True);bt=np.zeros((len(ub),nt));bb=np.zeros((len(ub),nt));nt_b=np.bincount(inv,weights=top.astype(float),minlength=len(ub));nb_b=np.bincount(inv,weights=bot.astype(float),minlength=len(ub))
    for j in range(nt):bt[:,j]=np.bincount(inv,weights=(has[:,j]&top).astype(float),minlength=len(ub));bb[:,j]=np.bincount(inv,weights=(has[:,j]&bot).astype(float),minlength=len(ub))
    reps=np.empty((boot,nt))
    for r in range(boot):
        w=np.bincount(rng.integers(0,len(ub),len(ub)),minlength=len(ub)).astype(float)
        reps[r]=((w@bt+EPS)/(w@nt_b+2*EPS))/((w@bb+EPS)/(w@nb_b+2*EPS))
    lo=np.percentile(reps,2.5,axis=0);hi=np.percentile(reps,97.5,axis=0);return lift,lo,hi,ct,cb

def battery():
    rng=np.random.default_rng(0);n=4000;s=rng.normal(size=n);top=s>np.percentile(s,90);bot=s<np.percentile(s,10)
    has=np.zeros((n,3),bool);has[:,0]=rng.random(n)<np.where(top,0.6,0.1);has[:,1]=rng.random(n)<0.3;has[:,2]=rng.random(n)<np.where(bot,0.5,0.05)
    blocks=rng.integers(0,200,n);lift,lo,hi,ct,cb=lift_table(has,top,bot,blocks,rng,boot=100)
    assert lift[0]>3 and lo[0]>1,(lift[0],lo[0]);assert lo[1]<1<hi[1];assert hi[2]<1 and lift[2]<0.3
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=3,script_sha256=M.sha(__file__)));print('term associations battery PASS 3',flush=True)

def terms():
    """Run the certified extractor on every release store with caption records (rerunnable on partial files)."""
    import subprocess
    for name,store in STORES.items():
        if not (store/'captions'/f'arm-empty_{MODEL}.jsonl').exists():print(name,'no captions yet');continue
        if name=='existing' and (store/'caption_terms_cache.parquet').exists():print(name,'cache present');continue
        rc=subprocess.run([sys.executable,str(ROOT/'graph_pipeline/legc_corpus_extract.py')],env=dict(os.environ,CAPTION_STORE=str(store)),cwd=str(ROOT/'graph_pipeline')).returncode
        print(name,'extractor rc',rc,flush=True)

def load_terms(name):
    """(view table with image_uid, parent original row, view_kind, direction, decile, cell) joined with the term cache."""
    store=STORES[name];cache=store/'caption_terms_cache.parquet'
    if not cache.exists():return None
    tc=pd.read_parquet(cache);tc=tc[tc.model==MODEL].drop_duplicates('image_uid',keep='last')[['image_uid','terms']]
    if name=='existing':
        v=pd.read_parquet(store/'views.parquet')[['image_uid','global_index','kind']].rename(columns={'global_index':'original_global_index'});v['view_kind']=np.where(v.kind=='whole','retained_rectangle','existing_crop');v['direction']=0;v['decile']=0;v['cell']=-1
    elif name=='p1':
        v=pd.read_parquet(store/'sample.parquet')[['image_uid','global_index']].rename(columns={'global_index':'original_global_index'});v['view_kind']='retained_rectangle';v['direction']=0;v['decile']=0;v['cell']=-1
    else:
        v=pd.read_parquet(store/'sample.parquet')[['image_uid','original_global_index','view_kind','direction','decile']+(['cell'] if 'cell' in pd.read_parquet(store/'sample.parquet').columns else [])]
        if 'cell' not in v:v['cell']=-1
    v=v.merge(tc,on='image_uid',how='inner');v['store']=name;return v

def place():
    import pyarrow.parquet as pq
    man=pq.read_table(GEO/'manifest.parquet',columns=['global_index','original_global_index','lv95_easting','lv95_northing','source']).to_pandas()
    man['block']=(np.floor(man.lv95_easting/5000).astype(np.int64)*100000+np.floor(man.lv95_northing/5000).astype(np.int64));return man.set_index('original_global_index')

def image_level():
    """Term associations with each direction's image score over all captioned rectangle / whole views (one view per image)."""
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    t0=time.time();rng=np.random.default_rng(SEED);parts=[x for x in (load_terms(n) for n in ('p1','p2','existing')) if x is not None]
    v=pd.concat(parts);v=v[v.view_kind=='retained_rectangle'].drop_duplicates('original_global_index');man=place()
    v=v[v.original_global_index.isin(man.index)].copy();v['compact']=man.loc[v.original_global_index,'global_index'].to_numpy();v['block']=man.loc[v.original_global_index,'block'].to_numpy();v['source']=man.loc[v.original_global_index,'source'].to_numpy()
    mean=np.load(SCORES/'mean.npy',mmap_mode='r');sc=np.asarray(mean[np.sort(v.compact.to_numpy())][:, :R],np.float32);order=np.argsort(v.compact.to_numpy());v=v.iloc[order].reset_index(drop=True)
    dirs=pd.read_parquet(G.OUT/'direction_atlas_r1024/directions.parquet').set_index('direction')
    vocab=pd.Series([t for ts in v.terms for t in set(ts)]).value_counts();vocab=vocab[vocab>=MIN_TOP];terms_=list(vocab.index);tix={t:i for i,t in enumerate(terms_)}
    has=np.zeros((len(v),len(terms_)),bool)
    for i,ts in enumerate(v.terms):
        for t in set(ts):
            j=tix.get(t)
            if j is not None:has[i,j]=True
    print('images with terms',len(v),'terms',len(terms_),'stores',v.store.value_counts().to_dict(),f'{time.time()-t0:.0f}s',flush=True)
    (OUT/'image_level').mkdir(parents=True,exist_ok=True);summary=[];half=(v.block.to_numpy()%2==0);src=v.source.to_numpy()
    for d in range(1,R+1):
        s=sc[:,d-1];ok=np.isfinite(s);top=ok&(s>=dirs.loc[d,'q90']);bot=ok&(s<=dirs.loc[d,'q10'])
        if top.sum()<MIN_TOP or bot.sum()<MIN_TOP:continue
        lift,lo,hi,ct,cb=lift_table(has,top,bot,v.block.to_numpy(),rng)
        lA=lift_table(has,top&half,bot&half,v.block.to_numpy(),rng,boot=50);lB=lift_table(has,top&~half,bot&~half,v.block.to_numpy(),rng,boot=50)
        agree=(np.sign(np.log(lA[0]))==np.sign(np.log(lB[0])))&(((lA[1]>1)&(lB[1]>1))|((lA[2]<1)&(lB[2]<1)))
        rows=[]
        for j in np.argsort(-np.abs(np.log(lift))):
            if ct[j]+cb[j]<MIN_TOP:continue
            per_src={}
            for sname in np.unique(src):
                m=src==sname
                if (top&m).sum()>=50 and (bot&m).sum()>=50:
                    pt=(has[top&m,j].mean());pb=(has[bot&m,j].mean());per_src[str(sname)]=(None if pt==0 and pb==0 else round(float((pt+1e-3)/(pb+1e-3)),2))   # no occurrence in either decile: no evidence
            rows.append(dict(term=terms_[j],lift=round(float(lift[j]),3),ci_lo=round(float(lo[j]),3),ci_hi=round(float(hi[j]),3),n_top=int(ct[j]),n_bottom=int(cb[j]),share_top=round(float(ct[j]/max(top.sum(),1)),3),share_bottom=round(float(cb[j]/max(bot.sum(),1)),3),
                             split_half_agree=bool(agree[j]),lift_half_A=round(float(lA[0][j]),2),lift_half_B=round(float(lB[0][j]),2),per_source_lift=per_src))
            if len(rows)>=60:break
        pos=[r for r in rows if r['lift']>1][:12];neg=[r for r in rows if r['lift']<1][:12]
        # counterexamples: top-decile images lacking the leading positive term; bottom-decile images carrying it
        cx={}
        if pos:
            j=tix[pos[0]['term']];cx=dict(term=pos[0]['term'],top_without=[int(x) for x in v.original_global_index.to_numpy()[np.flatnonzero(top&~has[:,j])[:6]]],bottom_with=[int(x) for x in v.original_global_index.to_numpy()[np.flatnonzero(bot&has[:,j])[:6]]],share_top_without=round(float((top&~has[:,j]).sum()/max(top.sum(),1)),3))
        M.save(OUT/'image_level'/f'd{d:03d}.json',dict(direction=d,n_top=int(top.sum()),n_bottom=int(bot.sum()),terms=rows,counterexamples=cx,note='verbatim extractor terms; lift of presence in the corpus top decile vs bottom decile of the image score among captioned views; block bootstrap over 5-km blocks; no threshold, no prompt'))
        summary.append(dict(direction=d,n_top=int(top.sum()),n_bottom=int(bot.sum()),n_terms_ci_excl_1=int(((lo>1)|(hi<1)).sum()),n_terms_reproducible=int((agree&((lo>1)|(hi<1))).sum()),
            positive_terms=' · '.join(f"{r['term']} ×{r['lift']:.1f}" for r in pos[:6]),negative_terms=' · '.join(f"{r['term']} ×{r['lift']:.2f}" for r in neg[:6])))
        if d%32==0:print('direction',d,f'{time.time()-t0:.0f}s',flush=True)
    pd.DataFrame(summary).to_parquet(OUT/'image_level_summary.parquet',index=False)
    M.save(OUT/'image_level_complete.json',dict(complete=True,images=len(v),terms=len(terms_),directions=len(summary),stores=v.store.value_counts().to_dict(),script_sha256=M.sha(__file__),seconds=time.time()-t0))
    print('image-level associations complete',len(summary),'directions',f'{time.time()-t0:.0f}s',flush=True)

def window_level():
    """Window captions against the window's cell score for its direction; atom associations over the window's cells."""
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    v=load_terms('p2')
    if v is None:print('no p2 terms yet');return
    w=v[(v.view_kind=='linked_window')&(v.direction>0)].copy();man=place();w=w[w.original_global_index.isin(man.index)].copy();w['block']=man.loc[w.original_global_index,'block'].to_numpy()
    rng=np.random.default_rng(SEED);t0=time.time()
    import sparse_atom_full_gram as GG,direct_atom_exact_kernel as E
    from sparse_atom_direction_photos import cell_scores
    from prepare_exterior_v1_existing_captions import window as window_bits
    V=np.load(G.OUT/'token_scores_r1024/axes_f32.npy');offset=np.load(G.OUT/'token_scores_r1024/offset_f32.npy');layout,ptr,ix,val,norms,bits,_=GG.open_archive();lut=E.half_lut()
    # cell score of the window's cell for its direction, and the atoms firing in the window's cells
    cs=np.full(len(w),np.nan,np.float32);atoms_of=[]
    for i,r in enumerate(w.itertuples()):
        scores,contrib,fires,n=cell_scores(int(r.original_global_index),V,offset,ptr,ix,val,norms,bits,lut);cs[i]=scores[int(r.cell),int(r.direction)-1]
        foot=window_bits(int(r.cell));cells=[c for c in range(64) if (foot>>c)&1];at=set()
        for c in cells:
            t=int(r.original_global_index)*64+c;lo,hi=int(ptr[t]),int(ptr[t+1]);at.update(int(x) for x in np.asarray(ix[lo:hi]))
        atoms_of.append(at)
        if i%5000==0:print('window scores',i,'/',len(w),f'{time.time()-t0:.0f}s',flush=True)
    w['cell_score']=cs;vocab=pd.Series([t for ts in w.terms for t in set(ts)]).value_counts();vocab=vocab[vocab>=MIN_TOP];terms_=list(vocab.index);tix={t:i for i,t in enumerate(terms_)}
    has=np.zeros((len(w),len(terms_)),bool)
    for i,ts in enumerate(w.terms):
        for t in set(ts):
            j=tix.get(t)
            if j is not None:has[i,j]=True
    (OUT/'window_level').mkdir(parents=True,exist_ok=True);summary=[]
    dec=w.decile.to_numpy() if 'decile' in w else np.zeros(len(w),int)
    for d in sorted(w.direction.unique()):
        m=(w.direction==d).to_numpy();s=w.cell_score.to_numpy();ok=m&np.isfinite(s)
        # pole windows of the direction (deciles 9-10 vs 1-2 of the photograph's image score) where present, else cell-score quartiles
        if (ok&(dec>=9)).sum()>=10 and (ok&(dec<=2)&(dec>0)).sum()>=10:top=ok&(dec>=9);bot=ok&(dec<=2)&(dec>0);design='pole deciles 9-10 vs 1-2'
        elif ok.sum()>=4*MIN_TOP:top=ok&(s>=np.nanpercentile(s[ok],75));bot=ok&(s<=np.nanpercentile(s[ok],25));design='cell-score quartiles'
        else:continue
        lift,lo,hi,ct,cb=lift_table(has,top,bot,w.block.to_numpy(),rng,boot=100)
        rows=[dict(term=terms_[j],lift=round(float(lift[j]),3),ci_lo=round(float(lo[j]),3),ci_hi=round(float(hi[j]),3),n_top=int(ct[j]),n_bottom=int(cb[j])) for j in np.argsort(-np.abs(np.log(lift))) if ct[j]+cb[j]>=5][:40]
        M.save(OUT/'window_level'/f'd{int(d):03d}.json',dict(direction=int(d),windows=int(ok.sum()),n_top=int(top.sum()),n_bottom=int(bot.sum()),design=design,terms=rows,note='window captions of the linked cells; small per-direction counts under the phase-2 subset, intervals shown'))
        summary.append(dict(direction=int(d),windows=int(ok.sum()),n_top=int(top.sum()),n_bottom=int(bot.sum()),design=design,n_terms_ci_excl_1=int(((lo>1)|(hi<1)).sum()),positive_terms=' · '.join(f"{r['term']} ×{r['lift']:.1f}" for r in [x for x in rows if x['lift']>1][:6])))
    pd.DataFrame(summary).to_parquet(OUT/'window_level_summary.parquet',index=False)
    # atoms: windows where the atom fires vs where it does not
    cnt=defaultdict(int)
    for at in atoms_of:
        for a in at:cnt[a]+=1
    atoms=[a for a,c in cnt.items() if c>=100];arows=[]
    for a in atoms:
        fire=np.array([a in at for at in atoms_of]);lift,lo,hi,ct,cb=lift_table(has,fire,~fire,w.block.to_numpy(),rng,boot=50)
        top_terms=[dict(term=terms_[j],lift=round(float(lift[j]),2),ci_lo=round(float(lo[j]),2),ci_hi=round(float(hi[j]),2),n_fire=int(ct[j])) for j in np.argsort(-lift)[:8] if ct[j]>=MIN_TOP]
        arows.append(dict(atom=int(a),windows_firing=int(fire.sum()),terms=top_terms))
    M.save(OUT/'atom_terms.json',dict(atoms=len(arows),records=arows,note='terms enriched in windows whose retained cells carry the atom (any weight) vs windows without it'))
    M.save(OUT/'window_level_complete.json',dict(complete=True,windows=len(w),terms=len(terms_),directions=len(summary),atoms=len(arows),script_sha256=M.sha(__file__)))
    print('window-level complete',len(summary),'directions',len(arows),'atoms',flush=True)

def report():
    s=pd.read_parquet(OUT/'image_level_summary.parquet');print(s.head(24).to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','terms','image-level','window-level','report']);a=ap.parse_args()
    dict(battery=battery,terms=terms,**{'image-level':image_level,'window-level':window_level},report=report)[a.mode]()
