"""Empirical capture-level missing-support envelopes in frozen axis coordinates.

One capture-weighted empirical training footprint and count-matched random
thinning per intact view; all eligible views enter. These are finite simulated
mask diagnostics, not guarantees for arbitrary natural masks.
"""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from . import model as M,evaluate as E,fit as F,moments as MO,schema as S
from .release_utils import bundle,instrument
from .store import atomic_json,atomic_npz,require,hunit,hkeys,sha,fast_identity,same_identity

def predictors(tb,state,V,z):
    diag=M.mask_diagnostics(tb.bits,state,V=V)
    common=torch.cat([diag['n_cells'][:,None]/64,diag['log_cond'][:,None],M.bits_to_mask(tb.bits)],1)
    specific=torch.stack([diag['axis_leverage'],diag['energy'],z.abs()],2)
    return common.cpu().numpy(),specific.cpu().numpy(),diag

def dataset(store,key,stream,device,stage='calibrate',block=None):
    state,V,mean,_,item=instrument(store,key,device)
    src=E.stream_source(store,stream,256,stage=stage,block=block)
    fp=pd.read_parquet(store.out/'footprints.parquet').groupby('usable_bits').fit_mass.sum()
    fp=fp[(fp.index!=np.uint64(2**64-1))&(fp>0)]
    require(len(fp)>0,'No training partial footprints available for mask calibration')
    bits=fp.index.to_numpy(np.uint64);cdf=np.cumsum(fp.to_numpy());cdf/=cdf[-1]
    directory=F.trials_root(store)/'_calibration'/key/stream;directory.mkdir(parents=True,exist_ok=True)
    identity=dict(model=key,stream=stream,views=src.views_sha(),axes=sha(item['axes']['axes']),code=sha(Path(__file__)))
    complete=directory/'complete.json'
    if complete.exists():
        old=json.loads(complete.read_text())
        if old['identity']==identity and all(same_identity(f) for f in old['files']):return old
    intact=src.views[src.views.n_usable==64];counts=intact.groupby('capture_id').size();P=len(counts)
    files=[];rows=0
    for index,batch in enumerate(src.batches()):
        path=directory/f'{index:07d}.npz';meta=path.with_suffix('.json')
        if meta.exists():
            old=json.loads(meta.read_text())
            if old['identity']==identity and same_identity(old['file']):files.append(old['file']);rows+=old['rows'];continue
        tb=M.as_torch(batch,device);eligible=tb.n_cells==64
        if not eligible.any():continue
        full,view=M.subset_tokens(tb,eligible[tb.tok_view]);ids=np.asarray(batch.rows)[view.cpu().numpy()]
        captures=np.asarray(batch.capture)[view.cpu().numpy()]
        with torch.no_grad():target=(M.view_solve(full,state)-mean)@V
        selected=bits[np.minimum(np.searchsorted(cdf,hunit('calibration-real-mask',ids.astype(np.uint64))),len(bits)-1)]
        n=S.popcount64(selected);random=np.zeros(len(ids),np.uint64)
        from .hashing import stream as draw
        hashes=draw('calibration-random-thinning',(ids[:,None].astype(np.uint64)<<np.uint64(6))+np.arange(64,dtype=np.uint64))
        order=np.argsort(hashes,axis=1,kind='stable')
        for j in range(len(ids)):random[j]=np.bitwise_or.reduce(np.uint64(1)<<order[j,:n[j]].astype(np.uint64))
        data=[]
        for treatment,footprints in enumerate((selected,random)):
            masks=M.bits_to_mask(footprints,device)
            part,vi=M.subset_tokens(full,masks[full.tok_view,full.tok_cell].bool())
            with torch.no_grad():z=(M.view_solve(part,state)-mean)@V
            common,specific,diag=predictors(part,state,V,z)
            data.append(dict(capture_id=captures,global_index=ids,treatment=np.full(len(ids),treatment,np.int8),
                bits=footprints,weight=1/(P*counts.reindex(captures).to_numpy()*2),common=common.astype(np.float32),
                specific=specific.astype(np.float32),error=(z-target).abs().cpu().numpy().astype(np.float32),
                unidentified=diag['unidentified'].cpu().numpy().astype(np.float32),
                zero_energy=diag['zero_energy'].cpu().numpy()))
        arrays={k:np.concatenate([d[k] for d in data]) for k in data[0]}
        atomic_npz(path,**arrays);f=fast_identity(path,full=False);files.append(f);rows+=len(arrays['capture_id'])
        atomic_json(meta,dict(identity=identity,file=f,rows=len(arrays['capture_id'])))
    out=dict(identity=identity,files=files,rows=rows,captures=P,axes=state.H+state.Q,
        masks_per_intact_view=2,scope='all intact held-out views; real footprint plus count-matched random mask',
        unavailable_captures=int(src.views.capture_id.nunique()-P),missing_support_truth='intact model score, not latent landscape truth')
    atomic_json(complete,out);return out

def fit_quantile(record,path,device='cpu',tau=.9):
    """Streamed convex pinball regression, all axes, shared/common plus axis predictors."""
    path=Path(path);identity=dict(dataset=record['identity'],tau=tau,fitter=sha(Path(__file__)))
    if path.exists():
        saved=json.loads(path.with_suffix('.json').read_text())
        if saved['identity']==identity:return dict(np.load(path)),saved
    require(record['files'],'No eligible selection captures for quantile calibration')
    with np.load(record['files'][0]['path']) as first:
        D=first['common'].shape[1];P=first['specific'].shape[2]
    K=record['axes'];sw=0.;sx=np.zeros(D);sx2=np.zeros(D);ss=np.zeros((K,P));ss2=np.zeros_like(ss)
    for f in record['files']:
        with np.load(f['path']) as z:
            w=z['weight'];x=z['common'];s=z['specific'];sw+=w.sum()
            sx+=w@x;sx2+=w@(x.astype(float)**2);ss+=np.einsum('n,nkj->kj',w,s);ss2+=np.einsum('n,nkj->kj',w,s.astype(float)**2)
    require(sw>0,'No intact selection capture supports calibration')
    xm=sx/sw;xs=np.sqrt(np.maximum(0,sx2/sw-xm*xm));xs[xs<1e-12]=1
    sm=ss/sw;sscale=np.sqrt(np.maximum(0,ss2/sw-sm*sm));sscale[sscale<1e-12]=1
    def value(flat):
        coeff=torch.tensor(flat.reshape(1+D+P,K),dtype=torch.float64,device=device,requires_grad=True)
        total=0.
        for f in record['files']:
            with np.load(f['path']) as z:
                x=torch.as_tensor((z['common']-xm)/xs,device=device,dtype=torch.float64)
                s=torch.as_tensor((z['specific']-sm)/sscale,device=device,dtype=torch.float64)
                y=torch.as_tensor(z['error'],device=device,dtype=torch.float64)
                w=torch.as_tensor(z['weight']/sw,device=device,dtype=torch.float64)
                pred=coeff[0]+x@coeff[1:1+D]+(s*coeff[1+D:].T).sum(2)
                r=y-pred;loss=(w[:,None]*torch.maximum(tau*r,(tau-1)*r)).sum()/K
                loss.backward();total+=float(loss.detach())
        penalty=.001*(coeff[1:]**2).sum()/K;penalty.backward();total+=float(penalty.detach())
        return total,coeff.grad.cpu().numpy().ravel()
    result=minimize(value,np.zeros((1+D+P)*K),jac=True,method='L-BFGS-B',options=dict(maxiter=200,ftol=1e-10,gtol=1e-7,maxcor=10))
    arrays=dict(coefficients=result.x.reshape(1+D+P,K),common_mean=xm,common_scale=xs,specific_mean=sm,specific_scale=sscale)
    atomic_npz(path,**arrays)
    meta=dict(identity=identity,converged=bool(result.success),reason=str(result.message),iterations=result.nit,
              objective=float(result.fun),numerical_limit=200,tau=tau,l2=.001,all_axes=K)
    atomic_json(path.with_suffix('.json'),meta);return arrays,meta

def predict(model,common,specific):
    c=model['coefficients'];D=len(model['common_mean'])
    return np.maximum(0,c[0]+((common-model['common_mean'])/model['common_scale'])@c[1:1+D]+
        (((specific-model['specific_mean'])/model['specific_scale'])*c[1+D:].T).sum(2))

def residual_maxima(record,model,treatment=None):
    require(record['files'],'No intact held-out reference views available')
    ids=np.unique(np.concatenate([np.load(f['path'])['capture_id'] for f in record['files']]))
    maxima=np.full((len(ids),record['axes']),-np.inf,np.float32)
    for f in record['files']:
        with np.load(f['path']) as z:
            use=np.ones(len(z['capture_id']),bool) if treatment is None else z['treatment']==treatment
            residual=z['error'][use]-predict(model,z['common'][use],z['specific'][use])
            # A nonnegative envelope necessarily covers a zero error. Such rows
            # cannot fail when a negative calibration offset is clipped at zero.
            residual[z['error'][use]==0]=-np.inf
            np.maximum.at(maxima,np.searchsorted(ids,z['capture_id'][use]),residual)
    return ids,maxima

def run(store,args):
    from . import place_calibrate as PC
    started=time.time();final=bundle(store);MO.set_threads(args);device,_=MO.device_of(args)
    directory=store.out/'calibration';directory.mkdir(exist_ok=True);results={};products=[];support=None
    for key in final['models']:
        selection=dataset(store,key,'selection',device)
        calibration=dataset(store,key,'calibration',device)
        levels=[.5,.8,.9,.95];fits={}
        # The registered regression is tau=.9. Other reporting levels are
        # offsets of that frozen error scale, not three extra fitted models.
        model_path=directory/f'{key}_quantile_0.9.npz'
        model,fit=fit_quantile(selection,model_path,device,tau=.9)
        ids,residual=residual_maxima(calibration,model)
        products += [model_path,model_path.with_suffix('.json')]
        for level in levels:
            # The order statistic is conditional empirical calibration; dependence
            # between captures precludes an exchangeability/conformal guarantee.
            offset=np.quantile(residual,level,axis=0,method='higher')
            path=directory/f'{key}_offset_{level}.npz';atomic_npz(path,level=level,offset=offset)
            fits[str(level)]=dict(fit=fit,offsets=str(path),model=str(model_path),calibration_captures=len(ids))
            products.append(path)
        state,_,_,_,_=instrument(store,key,device)
        place=dict(status='not applicable: no geographic head in this visual instrument')
        if state.heads is not None:
            if support is None:support=PC.training_support(store)
            del state
            place,pp=PC.calibrate_model(store,key,device,support);products+=pp
        results[key]=dict(levels=fits,
            missing_support_status='empirically calibrated' if all(x['fit']['converged'] for x in fits.values()) else 'quantile optimization incomplete',
            place_predictive_variation=place,
            natural_mask_coverage='not guaranteed',view_mask_selection=calibration['scope'])
    atomic_json(directory/'calibration.json',results)
    store.write_receipt('calibrate',[directory/'calibration.json',*products],started=started,counts=dict(models=len(results)),
                        extra=dict(partial=any(r['missing_support_status']!='empirically calibrated' or
                            any(r['place_predictive_variation'].get(k,{}).get('status','empirically calibrated')!='empirically calibrated'
                                for k in ('footprint','intact')) for r in results.values()),
                            completed_component='missing-support and independent-acquisition place-error envelopes'))
    return results
