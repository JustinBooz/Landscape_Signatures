"""Measured caption vocabulary on frozen axes, with held-out language confirmation.

Captions do not rotate axes or change their order. Exact original-image identity
and a caption footprint wholly inside admitted cells are required for association;
other captions remain vocabulary nominations. No automatic human-review status.
"""
import json,time,shutil,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from scipy import sparse
from . import config as C,evaluate as E,fit as F
from .store import require,atomic_json,atomic_npz,sha,StageRefused
from .release_utils import bundle,open_confirmation
from .resources import Tranche,Boundary


def fit_logistic(X,y,w,ridge):
    require(len(X)>0 and np.isfinite(X).all(),'No finite language fit population')
    w=np.asarray(w,float);w=w/w.sum();y=np.asarray(y,float)
    require(0<float(w@y)<1,'Term has no training variation; association unidentified')
    def objective(b):
        eta=X@b;p=expit(eta)
        loss=w@(np.logaddexp(0,eta)-y*eta)+ridge*(b[1:]@b[1:])
        grad=X.T@(w*(p-y));grad[1:]+=2*ridge*b[1:]
        return loss,grad
    result=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=300,ftol=1e-11,gtol=1e-7))
    return dict(coefficients=result.x.tolist(),converged=bool(result.success),reason=str(result.message),ridge=ridge)


def logloss(model,X,y):
    eta=X@np.asarray(model['coefficients']);return np.logaddexp(0,eta)-np.asarray(y)*eta


def fit_logistic_many(X,Y,w,ridge,device='cpu',check_budget=lambda:None):
    """Independent ridge-logistic heads batched on a GPU; same per-term objective.

    Column batches bound memory only. All terms and all eligible rows remain in
    their own original regressions; no shared coefficient or vocabulary cutoff.
    """
    import torch
    x=torch.as_tensor(X,dtype=torch.float64,device=device)
    y=torch.as_tensor(Y,dtype=torch.float64,device=device)
    weight=torch.as_tensor(w/np.sum(w),dtype=torch.float64,device=device)
    K=Y.shape[1]
    def objective(flat):
        check_budget();b=torch.as_tensor(flat.reshape(X.shape[1],K),device=device)
        eta=x@b;prob=torch.sigmoid(eta)
        value=(weight[:,None]*(torch.nn.functional.softplus(eta)-y*eta)).sum()+ridge*(b[1:]**2).sum()
        grad=x.T@(weight[:,None]*(prob-y));grad[1:]+=2*ridge*b[1:]
        return float(value)/K,grad.cpu().numpy().ravel()/K
    result=minimize(objective,np.zeros(X.shape[1]*K),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=300,ftol=1e-12,gtol=1e-7/max(1,K),maxcor=10))
    coef=result.x.reshape(X.shape[1],K);residual=np.max(np.abs(result.jac.reshape(X.shape[1],K)*K),axis=0)
    return [dict(coefficients=coef[:,j].tolist(),converged=bool(result.success and residual[j]<=1e-5),
                 reason=str(result.message),ridge=ridge,gradient_residual=float(residual[j]),
                 numerical_gradient_tolerance=1e-5,iterations=result.nit) for j in range(K)]


def many_logloss(models,X,Y):
    coef=np.column_stack([m['coefficients'] for m in models]);eta=X@coef
    return np.logaddexp(0,eta)-Y*eta


def choose_ridge_many(X,Y,w,Xs,Ys,ws,grid,device,check_budget):
    best=[None]*Y.shape[1]
    for ridge in grid:
        models=fit_logistic_many(X,Y,w,float(ridge),device,check_budget)
        losses=ws@many_logloss(models,Xs,Ys)/ws.sum()
        for j,m in enumerate(models):
            m['selection_logloss']=float(losses[j])
            if m['converged'] and (best[j] is None or (losses[j],-ridge)<(best[j]['selection_logloss'],-best[j]['ridge'])):best[j]=m
    return best


def weights(frame):
    """Captures, their captioned original views, then caption observations."""
    per_view=frame.groupby(['capture_id','global_index']).size()
    views=frame.groupby('capture_id').global_index.nunique();P=len(views)
    count=per_view.reindex(pd.MultiIndex.from_frame(frame[['capture_id','global_index']])).to_numpy()
    return 1/(P*frame.capture_id.map(views).to_numpy()*count)


def nuisance(frame,training=None):
    cats=['source_code','season','campaign','model','lang']
    schema={} if training is None else training
    cols=[np.ones(len(frame))];names=['intercept']
    for key in cats:
        values=frame[key].fillna('missing').astype(str)
        if training is None:schema[key]=sorted(set(values)|{'missing'})
        values=values.where(values.isin(schema[key]),'missing')
        # Full one-hot coding with ridge is intentional; intercept is unpenalized.
        for label in schema[key]:cols.append(values.eq(label).to_numpy(float));names.append(key+'='+label)
    cols.append(frame.n_usable.to_numpy(float)/64);names.append('retained_fraction')
    return np.column_stack(cols),schema,names


def _rectangle(row):
    if pd.notna(row.get('footprint_hex')):
        try:return int(str(row['footprint_hex']),16)
        except ValueError:return None
    if all(pd.notna(row.get(k)) for k in ('top','left','bottom','right')):
        t,l,b,r=[int(row[k]) for k in ('top','left','bottom','right')]
        if 0<=t<b<=8 and 0<=l<r<=8:return sum(1<<(i*8+j) for i in range(t,b) for j in range(l,r))
    return None


def inventory(store,snapshot_directory=None):
    """Read caption identities first. Neither vocabulary nor test terms select fits."""
    root=C.REPO/'v2_data'/'caption_campaign';parts=[];ledger=[]
    for cache in sorted(root.rglob('caption_terms_cache.parquet')):
        columns=pq.read_schema(cache).names
        index=pq.read_table(cache,columns=[c for c in columns if c!='terms']).to_pandas()
        mapping=None
        for name in ('views.parquet','sample.parquet','images_manifest.parquet'):
            path=cache.parent/name
            if path.exists():mapping=pd.read_parquet(path);break
        if mapping is not None:
            if 'original_global_index' in mapping:mapping['global_index']=mapping.original_global_index
            keep=['image_uid']+[c for c in ('global_index','footprint_hex','top','left','bottom','right','image_path','source_path') if c in mapping]
            if 'global_index' in index:index=index.drop(columns='global_index')
            index=index.merge(mapping[keep].drop_duplicates(),on='image_uid',how='left',validate='many_to_one')
        if 'global_index' not in index:
            # Legacy `row` can address another backbone manifest; never assume it
            # is the current original row. Resolve only exact image_uid matches.
            wanted=set(index.image_uid.astype(str));matches=[]
            for batch in pq.ParquetFile(C.INPUTS['manifest']).iter_batches(batch_size=100000,columns=['image_uid','global_index']):
                df=batch.to_pandas();df=df[df.image_uid.isin(wanted)]
                if len(df):matches.append(df)
            mapped=pd.concat(matches) if matches else pd.DataFrame(columns=['image_uid','global_index'])
            counts=mapped.groupby('image_uid').size();mapped=mapped[mapped.image_uid.isin(counts[counts==1].index)]
            index=index.merge(mapped,on='image_uid',how='left',validate='many_to_one')
        if 'lang' not in index:index['lang']='missing'
        index['campaign']=str(cache.parent.relative_to(root));index['cache']=str(cache)
        index['footprint']=pd.Series([_rectangle(row) for _,row in index.iterrows()],index=index.index,dtype='UInt64')
        source_hash=sha(cache)
        if snapshot_directory is not None:
            saved=Path(snapshot_directory)/f'{source_hash}.parquet';saved.parent.mkdir(parents=True,exist_ok=True)
            if not saved.exists():
                temporary=saved.with_suffix('.tmp');shutil.copyfile(cache,temporary)
                require(sha(temporary)==source_hash,'Caption cache changed during snapshot; retry before language fitting')
                temporary.replace(saved)
            index['original_cache']=str(cache);index['cache']=str(saved)
        ledger.append(dict(cache=str(cache),snapshot=str(saved) if snapshot_directory is not None else None,
                           sha256=source_hash,rows=len(index),resolved_original_rows=int(index.global_index.notna().sum())))
        parts.append(index)
    require(bool(parts),'No measured caption term stores found')
    index=pd.concat(parts,ignore_index=True);index=index[index.global_index.notna()].copy()
    index['global_index']=index.global_index.astype(np.int64)
    views=pd.read_parquet(store.out/'views.parquet',columns=['global_index','capture_id','group_id','capture_track','n_usable','usable_bits'])
    index=index.merge(views,on='global_index',how='inner',validate='many_to_one')
    # Uncropped legacy parents are admissible only on a fully retained image.
    def admitted(row):
        f=row.footprint
        if f is None or pd.isna(f):return int(row.usable_bits)==2**64-1
        return int(f)>0 and (int(f)&~int(row.usable_bits))==0
    index['association_eligible']=[admitted(r) for _,r in index.iterrows()]
    meta=pd.read_parquet(store.out/'captures_partition.parquet',columns=['capture_id','source_code','season','creator_id','identity_stratum','half'])
    index=index.merge(meta,on='capture_id',how='left',validate='many_to_one')
    return index,ledger


def terms_for(index):
    """Read labels only for the already chosen split and exact caption identities."""
    rows=[]
    for cache,sub in index.groupby('cache',sort=True):
        data=pq.read_table(cache,columns=['image_uid','model','terms'],filters=[('image_uid','in',sub.image_uid.unique().tolist())]).to_pandas()
        data=data.drop_duplicates(['image_uid','model'],keep='last')
        rows.append(sub.merge(data,on=['image_uid','model'],how='inner',validate='many_to_one'))
    return pd.concat(rows,ignore_index=True) if rows else index.assign(terms=pd.Series(dtype=object))


def scores_for(frame,manifest):
    """Join new frozen visual scores; no old direction scores are reused."""
    ids=np.sort(frame.global_index.unique());Z=np.full((len(ids),manifest['axes']),np.nan,np.float32)
    for file in manifest['view_scores']['files']:
        with np.load(file['path']) as z:
            pos=np.searchsorted(ids,z['global_index']);ok=pos<len(ids)
            ok[ok]&=ids[pos[ok]]==z['global_index'][ok]
            Z[pos[ok]]=z['scores'][ok]
    return Z[np.searchsorted(ids,frame.global_index.to_numpy())]


def choose_ridge(X,y,w,selection_X,selection_y,selection_w,grid):
    candidates=[]
    for lam in grid:
        fit=fit_logistic(X,y,w,float(lam))
        if fit['converged']:
            fit['selection_logloss']=float(selection_w@logloss(fit,selection_X,selection_y)/selection_w.sum())
            candidates.append(fit)
    require(bool(candidates),'No converged language head; no interpretation claimed')
    return min(candidates,key=lambda m:(m['selection_logloss'],-m['ridge']))


def capture_loss(frame,values):
    df=frame[['capture_id','global_index','group_id']].copy();df['loss']=values
    # Repeated caption campaigns first average within a view, then within capture.
    return df.groupby(['capture_id','global_index','group_id'],sort=True).loss.mean().reset_index().groupby(['capture_id','group_id'],sort=True).loss.mean().reset_index()


def run(store,args):
    from .final_test import supported
    from .local import fdr
    begun=time.time();store.verify('corpus_score');final=bundle(store)
    scores=json.loads((store.out/'release'/'scores.json').read_text())
    directory=store.out/'release'/'language'/(scores['model'][:12]+'-'+sha(Path(__file__))[:16]);directory.mkdir(parents=True,exist_ok=True)
    budget=Tranche(directory/'resources.json',F.trials_root(store),env='MLAXES_NAMING_HOURS',scope='caption association')
    if (directory/'caption_index.parquet').exists() and (directory/'inventory.json').exists():
        index=pd.read_parquet(directory/'caption_index.parquet');inventory_record=json.loads((directory/'inventory.json').read_text())['stores']
    else:
        index,inventory_record=inventory(store,F.trials_root(store)/'_language_inputs')
        index.to_parquet(directory/'caption_index.parquet',index=False)
        atomic_json(directory/'inventory.json',dict(stores=inventory_record,rows=len(index),eligible=int(index.association_eligible.sum()),
            candidate_only=int((~index.association_eligible).sum()),primary_geometry_unchanged=True))
    # Labels in final-test captions remain unopened until the candidate heads freeze.
    development=terms_for(index[index.association_eligible & (index.capture_track!=3)])
    require(len(development)>0,'No eligible, identity-linked caption development population')
    Z=scores_for(development,scores);finite=np.isfinite(Z).all(1)
    development=development[finite].reset_index(drop=True);Z=Z[finite]
    train=development.capture_track.to_numpy()==0;selection=development.capture_track.to_numpy()==1;cal=development.capture_track.to_numpy()==2
    require(train.any() and selection.any() and cal.any(),'Language fit/selection/calibration overlap inadequate')
    X,schema,names=nuisance(development[train]);Xs,_,_=nuisance(development[selection],schema);Xc,_,_=nuisance(development[cal],schema)
    weights_train=weights(development[train]);weights_sel=weights(development[selection]);weights_cal=weights(development[cal])
    vocabulary=sorted({(str(r.lang),str(t)) for r in development[train].itertuples() for t in r.terms})
    wordsets=[set(map(str,t)) for t in development.terms];languages=development.lang.astype(str).to_numpy()
    term_index={term:j for j,term in enumerate(vocabulary)};ii=[];jj=[]
    for i,(terms,lang) in enumerate(zip(wordsets,languages)):
        for term in terms:
            j=term_index.get((lang,term))
            if j is not None:ii.append(i);jj.append(j)
    presence=sparse.csr_matrix((np.ones(len(ii),np.float32),(ii,jj)),shape=(len(development),len(vocabulary)))
    del ii,jj
    Yfit=presence[train].tocsc();Ysel=presence[selection].tocsc();Ycal=presence[cal].tocsc()
    grid=C.CONTRACT['lambda_f_grid']['value'];claims=[];rows=[];boundary=None
    frozen=directory/'claims.json'
    if frozen.exists():
        document=json.loads(frozen.read_text());claims=document['claims'];boundary=document.get('resource_boundary');rows=json.loads((directory/'development.json').read_text())['rows']
    else:
        for axis in range(scores['axes']):
            pole={-1:None,1:None};started=time.time()
            try:
                budget.check();z=Z[train,axis];mean=float(weights_train@z);scale=float(np.sqrt(weights_train@((z-mean)**2)))
                if scale<=0:rows.append(dict(axis=axis,status='constant estimated score'));continue
                extended=np.column_stack([X,(z-mean)/scale]);extended_s=np.column_stack([Xs,(Z[selection,axis]-mean)/scale]);extended_c=np.column_stack([Xc,(Z[cal,axis]-mean)/scale])
                remaining=extended[:,-1]-X@np.linalg.lstsq(X,extended[:,-1],rcond=None)[0]
                conditional_energy=float(weights_train@(remaining*remaining))
                for start in range(0,len(vocabulary),64):  # computational column batch, not a term limit
                    budget.check();stop=min(len(vocabulary),start+64)
                    y=Yfit[:,start:stop].toarray();ys=Ysel[:,start:stop].toarray();yc=Ycal[:,start:stop].toarray()
                    varying=(weights_train@y>0)&(weights_train@y<1);cols=np.flatnonzero(varying)
                    if not len(cols):continue
                    y,ys,yc=y[:,cols],ys[:,cols],yc[:,cols]
                    base_path=directory/'heads'/'nuisance'/f'{start}.json';base_path.parent.mkdir(parents=True,exist_ok=True)
                    model_path=directory/'heads'/f'axis-{axis}'/f'{start}.json';model_path.parent.mkdir(parents=True,exist_ok=True)
                    if base_path.exists():bases=json.loads(base_path.read_text())
                    else:
                        bases=choose_ridge_many(X,y,weights_train,Xs,ys,weights_sel,grid,args.device,budget.check);atomic_json(base_path,bases)
                    if model_path.exists():models=json.loads(model_path.read_text())
                    else:
                        models=choose_ridge_many(extended,y,weights_train,extended_s,ys,weights_sel,grid,args.device,budget.check);atomic_json(model_path,models)
                    valid=[j for j in range(len(cols)) if bases[j] is not None and models[j] is not None]
                    if not valid:continue
                    gains=weights_cal@(many_logloss([bases[j] for j in valid],Xc,yc[:,valid])-many_logloss([models[j] for j in valid],extended_c,yc[:,valid]))
                    for j,gain in zip(valid,gains):
                        lang,term=vocabulary[start+cols[j]];base,model=bases[j],models[j]
                        coefficient=model['coefficients'][-1];sign=1 if coefficient>0 else -1
                        candidate=dict(axis=axis,lang=lang,term=term,mean=mean,scale=scale,model=model,nuisance=base,
                            conditional_score_variance=conditional_energy,calibration_gain=float(gain),sign=sign,training_presence=int(y[:,j].sum()))
                        if pole[sign] is None or (gain,term)>(pole[sign]['calibration_gain'],pole[sign]['term']):pole[sign]=candidate
                completed=[c for c in pole.values() if c is not None and c['calibration_gain']>0 and c['conditional_score_variance']>1e-12]
                for candidate in completed:
                    y=np.array([candidate['term'] in ts and language==candidate['lang'] for ts,language in zip(wordsets,languages)],float)[train]
                    replicated=[]
                    for half in (0,1):
                        use=development[train].half.to_numpy()==half
                        try:
                            hf=fit_logistic(extended[use],y[use],weights(development[train].loc[use]),candidate['model']['ridge'])
                            replicated.append(dict(half=half,converged=hf['converged'],coefficient=hf['coefficients'][-1],
                                                   sign_agrees=bool(np.sign(hf['coefficients'][-1])==candidate['sign'])))
                        except StageRefused as error:replicated.append(dict(half=half,converged=False,reason=str(error)))
                    candidate['replications']=replicated
                    candidate['sign_replicated']=all(r.get('converged') and r.get('sign_agrees') for r in replicated)
                claims.extend(completed);rows.append(dict(axis=axis,status='searched',eligible_terms=len(vocabulary),candidates=len(completed)))
            except Boundary as error:boundary=str(error);rows.append(dict(axis=axis,status='incomplete',reason=boundary))
            finally:
                budget.charge(f'axis-{axis}',time.time()-started,rows[-1]['status'] if rows else 'interrupted')
                atomic_json(directory/'development.json',dict(rows=rows,resource_boundary=boundary))
            if boundary:break
        # Only completed axis searches can nominate a pair. Later unsearched axes
        # require a separately declared continuation; none are called nameless.
        atomic_json(frozen,dict(model=scores['model'],claims=claims,nuisance_schema=schema,nuisance_columns=names,
            resource_boundary=boundary,axes_searched=sum(r['status']=='searched' for r in rows),axes_total=scores['axes'],
            selection='verbatim measured phrases, calibration-selected poles; no semantic rotation or invented synonym'))
    confirmation=[]
    if claims:
        open_confirmation(store,'language','characterize')
        test=terms_for(index[index.association_eligible & (index.capture_track==3)])
        Zt=scores_for(test,scores);Xt,_,_=nuisance(test,schema)
        sets=[set(map(str,t)) for t in test.terms];languages=test.lang.astype(str).to_numpy()
        for claim in claims:
            target=np.array([claim['term'] in terms and lang==claim['lang'] for terms,lang in zip(sets,languages)],float)
            extended=np.column_stack([Xt,(Zt[:,claim['axis']]-claim['mean'])/claim['scale']])
            ca=capture_loss(test,logloss(claim['model'],extended,target));cb=capture_loss(test,logloss(claim['nuisance'],Xt,target))
            meta=E.capture_meta(store,ca.capture_id.to_numpy())
            comparison=E.paired_bootstrap(ca.loss.to_numpy(),cb.loss.to_numpy(),ca.group_id.to_numpy(),E.block_design(store),
                creator=meta.creator_id.to_numpy(),purpose=f"language-{claim['axis']}-{claim['sign']}")
            confirmation.append(dict(claim,comparison=comparison,p=comparison['p'],individually_supported=supported(comparison) and claim.get('sign_replicated',False)))
    q=fdr([x['p'] if x['p'] is not None else 1 for x in confirmation],family_size=max(1,len(claims)))
    for c,qq in zip(confirmation,q):c.update(q=float(qq),naming='caption-supported candidate' if c['individually_supported'] and qq<=.05 else 'uncharacterized')
    out=dict(model=scores['model'],axes=scores['axes'],claims=confirmation,axes_searched=sum(r['status']=='searched' for r in rows),
        status='partial: unsearched axes remain unresolved' if boundary else 'automated association pass complete',
        photographic_review='not performed; requires two blinded human reviewers',
        concept_crosswalk=str(C.INPUTS['concept_atlas']/'concepts.parquet'),external_terms='crosswalk only; no photographic supervision',
        caption_scope=dict(indexed=len(index),eligible=int(index.association_eligible.sum()),development_rows=len(development)),
        remaining='source/block coefficient replication and contribution-map photographic cards remain required before full characterization')
    atomic_json(directory/'language.json',out);pointer=store.out/'release'/'language.json';atomic_json(pointer,dict(path=str(directory/'language.json'),status=out['status']))
    store.write_receipt('characterize',[pointer,directory/'language.json',frozen,directory/'inventory.json',directory/'caption_index.parquet'],started=begun,
                        counts=dict(claims=len(confirmation),axes=scores['axes']),extra=dict(partial=True))
    return out
