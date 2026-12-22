"""Local residual operators on retained sparse tokens, with original cells intact.

The outside-W operator is uncentred: no local mean is subtracted. Numerical
subspace iteration has an explicit residual criterion and resource boundary.
Configuration residuals use the same observed-token scoring rule. Missing cells
are absent throughout; this module never constructs zero-filled image fields.
"""
from dataclasses import replace
import json,time
from pathlib import Path
import numpy as np
import torch
from . import model as M,evaluate as E,identity as ID,archive as A,config as C
from .store import require,atomic_json,atomic_npz,sha,StageRefused


def project_out(W,x):
    return x-W@(W.T@x)


def residual_operator(source,state,columns):
    """P_perp A_context[(x-mu_c)(x-mu_c)' ] P_perp times columns.

    The context source supplies equal capture mass, equal eligible views per
    capture, and equal observed cells per view. All atom coordinates participate.
    """
    v=project_out(state.W,columns);out=torch.zeros_like(v);means=state.mu_c@v
    with torch.no_grad():
        for batch in source.batches():
            tb=M.as_torch(batch,state.device)
            dots=M._tok_dots(tb,v,torch.float64,cell=False)-means[tb.tok_cell]
            coef=dots*(tb.omega/tb.n_cells)[tb.tok_view,None]
            nz=tb.nz_tok();step=max(1,M.ELEM_CHUNK//max(1,v.shape[1]))
            for start in range(0,len(tb.idx),step):
                sl=slice(start,start+step)
                out.index_add_(0,tb.idx[sl],tb.val[sl,None].to(torch.float64)*coef[nz[sl]])
            by_cell=torch.zeros((64,v.shape[1]),dtype=torch.float64,device=state.device)
            by_cell.index_add_(0,tb.tok_cell,coef)
            out-=state.mu_c.T@by_cell
    return project_out(state.W,out)


def fit_outside(source,state,rank,path,check_budget=lambda:None,tol=1e-6,max_passes=100,seed=0):
    """Matrix-free Ritz fit; oversampling is numerical, never a scientific rank."""
    path=Path(path);meta=path.with_suffix('.json')
    identity=dict(views=source.views_sha(),rank=rank,seed=seed,tolerance=tol,code=sha(Path(__file__)),
                  W=M.tensor_sha(state.W) if hasattr(M,'tensor_sha') else _tensor_sha(state.W),
                  mean=_tensor_sha(state.mu_c))
    if path.exists() and meta.exists():
        record=json.loads(meta.read_text())
        if record['identity']==identity and record.get('converged'):
            with np.load(path) as a:return torch.as_tensor(a['vectors'],device=state.device),record
    dimension=state.W.shape[0]-state.H
    require(0<rank<=dimension,'Local residual rank exceeds the actual outside-W space')
    width=min(dimension,rank+8)
    rng=torch.Generator(device=state.device);rng.manual_seed(seed)
    q=project_out(state.W,torch.randn((state.W.shape[0],width),generator=rng,device=state.device,dtype=torch.float64))
    q=torch.linalg.qr(q,mode='reduced')[0];converged=False;trace=[]
    for iteration in range(max_passes):
        check_budget();aq=residual_operator(source,state,q)
        small=(q.T@aq);small=(small+small.T)/2
        ev,U=torch.linalg.eigh(small);ev=ev.flip(0);U=U.flip(1)
        vectors=q@U[:,:rank];av=aq@U[:,:rank]
        residual=torch.linalg.vector_norm(av-vectors*ev[:rank],dim=0)
        scale=torch.linalg.vector_norm(av,dim=0)
        ratio=residual/torch.clamp(scale,min=torch.finfo(torch.float64).tiny)
        converged=bool(torch.all(ratio<=tol))
        trace.append(dict(pass_number=iteration+1,max_relative_residual=float(ratio.max())))
        record=dict(identity=identity,converged=converged,trace=trace,eigenvalues=ev[:rank].cpu().tolist(),
            numerical_max_passes=max_passes,numerical_oversample=width-rank,
            centering='global training cell means only; no context mean',fit_weight='equal context capture mass')
        atomic_npz(path,vectors=vectors.cpu().numpy(),eigenvalues=ev[:rank].cpu().numpy())
        atomic_json(meta,record)
        if converged:break
        q=torch.linalg.qr(project_out(state.W,aq),mode='reduced')[0]
    return vectors,record


def _tensor_sha(x):
    import hashlib
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def context_source(store,stream,labels,label,stage='local_extensions',block=None,batch_views=256):
    views=ID.load_views(store,stream,stage=stage,block=block)
    ids=views.global_index.to_numpy(np.int64)
    require(len(labels)>int(ids.max(initial=-1)),'Context labels do not cover original image identities')
    views=views.loc[labels[ids]==label].copy().reset_index(drop=True)
    # Conditioning changes eligible views, but never grants one panorama more
    # population weight simply because more of its headings enter a context.
    counts=views.groupby('capture_id').size();P=len(counts)
    views['omega']=1/(P*views.capture_id.map(counts)) if P else np.zeros(0)
    flat=A.open_flat();amap=A.load_atom_map(store)
    return E.StreamSource(f'{stream}:context:{label}',views,
        lambda:A.flat_batches(flat,views,views.omega.to_numpy(),batch_views,amap),store.gen.atom_dim,
        dict(context_label=label,conditional_captures=P,batch_views=batch_views))


def residual_configuration(tb,state,theta=None):
    """Dense latent values only for the observed tokens, still in TB/CSR form.

    Supply a context-only theta to evaluate held-out cells. Supplying theta fitted
    to query cells would leak their outcomes; the evaluation driver must split
    the original token batch before calling this function.
    """
    theta=M.view_solve(tb,state) if theta is None else theta
    y=M._tok_dots(tb,state.W,torch.float64,cell=False)-(state.mu_c@state.W)[tb.tok_cell]
    a=theta[:,:state.H];q=theta[:,state.H:]
    predicted=a[tb.tok_view]
    if state.Q:predicted=predicted+torch.einsum('thq,tq->th',state.B[tb.tok_cell],q[tb.tok_view])
    residual=y-predicted
    return M.TB(idx=torch.arange(state.H,device=tb.device).repeat(tb.T),val=residual.to(torch.float32).reshape(-1),
        tok_view=tb.tok_view,tok_cell=tb.tok_cell,indptr=torch.arange(tb.T+1,device=tb.device)*state.H,
        omega=tb.omega,n_cells=tb.n_cells,bits=tb.bits,coords=tb.coords)


def registered_contexts():
    root=C.INPUTS['contexts'];record=json.loads((root/'contexts.json').read_text())
    # The files contain consecutive remapped labels, not original_labels.
    return root,[(family,j,name) for family,rec in record['families'].items()
                for j,name in enumerate(rec['names'])]


def fit_configuration(source,global_state,rank,path,check_budget=lambda:None,seed=0,max_passes=30):
    path=Path(path);metadata=path.with_suffix('.json')
    identity=dict(views=source.views_sha(),rank=rank,seed=seed,code=sha(Path(__file__)),
                  global_W=_tensor_sha(global_state.W),global_B=_tensor_sha(global_state.B),
                  global_mean=_tensor_sha(global_state.mu_c),penalties=vars(global_state.pen))
    if path.exists() and metadata.exists():
        rec=json.loads(metadata.read_text())
        if rec['identity']==identity and rec.get('converged'):return M.load_checkpoint(path,global_state.device)[0],rec
    def batches():
        for b in source.batches():
            check_budget()
            with torch.no_grad():yield residual_configuration(M.as_torch(b,global_state.device),global_state)
    pi,_,_=M.token_moments(batches,global_state.H,global_state.device)
    H=global_state.H;dev=global_state.device
    require(rank<=H*max(0,int((pi>0).sum())-1),'Insufficient observed positions for local configuration rank')
    state=M.State(torch.eye(H,dtype=torch.float64,device=dev),torch.zeros((64,H,0),dtype=torch.float64,device=dev),
        torch.zeros((64,H),dtype=torch.float64,device=dev),torch.zeros(H,dtype=torch.float64,device=dev),pi,
        replace(global_state.pen,alpha=0.,beta=0.,lambda_f=0.))
    tracker=None;init=None
    if path.exists() and metadata.exists() and json.loads(metadata.read_text())['identity']==identity:
        state,_,saved=M.load_checkpoint(path,dev)
        tracker=M.Convergence.from_state_dict(saved['tracker']) if 'tracker' in saved else None
    else:
        state,init=M.init_B(batches,state,'kappa',rank,seed=seed)
        require(state.Q==rank,'Local residual initialization rank deficient; no padded columns')
    def save(current,stats,progress,log):
        M.save_checkpoint(path,current,extra=dict(identity=identity,tracker=progress.state_dict()))
        atomic_json(metadata,dict(identity=identity,converged=progress.status=='converged',status=progress.status,
                                 passes=len(progress.trace),init=init,trace=progress.trace))
    fixed=M.fixed_dense(batches,state.mu_c,lambda_a=state.pen.lambda_a)
    state,log,tracker=M.run_passes(batches,state,max_passes=max_passes,update_basis=False,tracker=tracker,on_pass=save,fixed=fixed)
    return state,json.loads(metadata.read_text())


def content_losses(source,state,vectors):
    values=[]
    with torch.no_grad():
        for b in source.batches():
            tb=M.as_torch(b,state.device)
            base=M.token_T_losses(tb,state.W,state.mu_c)['t']
            dot=M._tok_dots(tb,vectors,torch.float64,cell=False)-(state.mu_c@vectors)[tb.tok_cell]
            gain=M._vsum(tb,(dot*dot).sum(1))/tb.n_cells
            values.append(torch.stack([base,base-gain],1).cpu().numpy())
    require(bool(values),'No local evaluation support')
    a=np.concatenate(values)
    return E.capture_losses(source.views,dict(base=a[:,0],loss=a[:,1]),keys=['base','loss'])[0]


def configuration_losses(source,global_state,local_state):
    """Context-only global and residual solves; query outcomes never enter theta."""
    values=[];offset=0
    with torch.no_grad():
        for b in source.batches():
            tb=M.as_torch(b,global_state.device)
            qb=source.views.s25_query_bits.to_numpy(np.uint64)[offset:offset+tb.V];offset+=tb.V
            qb=torch.as_tensor(qb.view(np.int64),device=tb.device)
            inq=((qb[tb.tok_view]>>tb.tok_cell)&1).bool()
            nq=torch.bincount(tb.tok_view[inq],minlength=tb.V);ok=(nq>0)&(nq<tb.n_cells)
            result=torch.full((tb.V,3),float('nan'),device=tb.device,dtype=torch.float64)
            if ok.any():
                context,vc=M.subset_tokens(tb,(~inq)&ok[tb.tok_view]);query,vq=M.subset_tokens(tb,inq&ok[tb.tok_view])
                require(torch.equal(vc,vq),'Local task view mismatch')
                theta=M.view_solve(context,global_state)
                rc=residual_configuration(context,global_state,theta);rq=residual_configuration(query,global_state,theta)
                original=M.view_pred_sqerr(query,global_state,theta)
                # Restore the unchanged outside-W error to both residual models.
                # The primary baseline is the actual frozen global model, not
                # a model with a second residual-mean adjustment added to it.
                outside=original['err']-M._vsum(rq,M._tok_sq(rq))
                result[vq,0]=original['err']/original['n']
                baseline=replace(local_state,B=local_state.B[:,:,:0])
                # Both compared models get the residual mean adjustment; the
                # measured increment must be configuration, not a second a solve.
                for col,st in ((2,baseline),(1,local_state)):
                    z=M.view_solve(rc,st);loss=M.view_pred_sqerr(rq,st,z)
                    result[vq,col]=(loss['err']+outside)/loss['n']
            values.append(result.cpu().numpy())
    require(bool(values),'No local configuration evaluation support')
    a=np.concatenate(values)
    return E.capture_losses(source.views,dict(base=a[:,0],loss=a[:,1],mean_adjusted=a[:,2]),
                            keys=['base','loss','mean_adjusted'])[0]


def arrangement_comparison(store,losses,purpose):
    """Configuration must improve on the second residual mean solve as well."""
    if 'mean_adjusted' not in losses:return None
    comparator=losses.copy();comparator['loss']=comparator.mean_adjusted
    return paired(store,losses,comparator,purpose+'-residual-mean')


def paired(store,candidate,comparator,purpose):
    require(np.array_equal(candidate.capture_id,comparator.capture_id),'Local comparisons have different captures')
    meta=E.capture_meta(store,candidate.capture_id.to_numpy())
    return E.paired_bootstrap(candidate.loss.to_numpy(),comparator.loss.to_numpy(),candidate.group_id.to_numpy(),
                             E.block_design(store),creator=meta.creator_id.to_numpy(),purpose=purpose)


def fdr(values,family_size=966):
    """Unperformed registered tests remain in the denominator, with p=1."""
    p=np.asarray(values,dtype=float);p[~np.isfinite(p)]=1
    require(len(p)<=family_size,'More tests than the registered local family')
    order=np.argsort(p,kind='stable');adjusted=np.minimum.accumulate((p[order]*family_size/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(p);out[order]=np.minimum(1,adjusted);return out


def run(store,args):
    from . import fit as F,moments as MO
    from .release_utils import instrument,open_confirmation
    from .resources import Tranche,Boundary
    from .final_test import supported
    begun=time.time();store.verify('corpus_score');MO.set_threads(args);device,_=MO.device_of(args)
    release=json.loads((store.out/'release'/'freeze.json').read_text());key=release['primary']
    state,_,_,_,_=instrument(store,key,device)
    directory=store.out/'release'/'local'/(key[:12]+'-'+sha(Path(__file__))[:16]);directory.mkdir(parents=True,exist_ok=True)
    budget=Tranche(directory/'resources.json',F.trials_root(store),env='MLAXES_LOCAL_HOURS',scope='local residual fitting')
    root,contexts=registered_contexts();require(len(contexts)*2==966,'Registered local context family changed')
    frozen=directory/'claims.json';ledger=[];claims=[];boundary=None
    global_source=E.stream_source(store,'fit',16)
    if frozen.exists():
        claims=json.loads(frozen.read_text())['claims']
        ledger=json.loads((directory/'development.json').read_text())['ledger']
    else:
        for family,label,name in contexts:
            labels=np.load(root/f'{family}.npy',mmap_mode='r')
            for route in ('content','configuration'):
                context_id=f'{family}-{label}-{route}';d=directory/context_id;d.mkdir(exist_ok=True)
                begin=time.time();entry=dict(context=context_id,family=family,label=label,name=name,route=route,rungs=[])
                try:
                    budget.check();train=context_source(store,'fit',labels,label,batch_views=16)
                    selection=context_source(store,'selection',labels,label,batch_views=16)
                    require(len(train.views)>0 and len(selection.views)>0,'No fit/selection support in this context')
                    rank=1;failures=0;winner=None
                    limit=state.D-state.H if route=='content' else 63*state.H
                    while rank<=limit and failures<2:
                        budget.check();extension='.npz' if route=='content' else '.pt'
                        lp=d/f'rank{rank}{extension}';gp=directory/'global'/f'{route}-{rank}{extension}';gp.parent.mkdir(exist_ok=True)
                        fit_fn=fit_outside if route=='content' else fit_configuration
                        loss_fn=content_losses if route=='content' else configuration_losses
                        fitted,fr=fit_fn(train,state,rank,lp,budget.check)
                        control,gr=fit_fn(global_source,state,rank,gp,budget.check)
                        require(fr['converged'] and gr['converged'],'Numerical fitting incomplete; not an unsupported scientific increment')
                        local_loss=loss_fn(selection,state,fitted);global_loss=loss_fn(selection,state,control)
                        base=local_loss.copy();base['loss']=base['base']
                        a=paired(store,local_loss,base,context_id+'-base');b=paired(store,local_loss,global_loss,context_id+'-global')
                        arrangement=arrangement_comparison(store,local_loss,context_id)
                        increment=None
                        if winner is not None:
                            prior=loss_fn(selection,state,winner['fitted'])
                            increment=paired(store,local_loss,prior,context_id+'-increment')
                        advance=supported(a) and supported(b) and (increment is None or supported(increment)) and (arrangement is None or supported(arrangement))
                        row=dict(rank=rank,model=str(lp),comparator=str(gp),against_base=a,against_global=b,
                                 incremental=increment,against_residual_mean=arrangement,selection_supported=advance,replication=[])
                        if advance:
                            for half in ('fitA','fitB'):
                                hs=context_source(store,half,labels,label,batch_views=16)
                                hf,hr=fit_fn(hs,state,rank,d/f'{half}-{rank}{extension}',budget.check)
                                require(hr['converged'],'Local half-fit incomplete')
                                hl=loss_fn(selection,state,hf)
                                hb=hl.copy();hb['loss']=hb.base
                                row['replication'].append(dict(half=half,
                                    against_base=paired(store,hl,hb,context_id+'-'+half+'-base'),
                                    against_global=paired(store,hl,global_loss,context_id+'-'+half),
                                    against_residual_mean=arrangement_comparison(store,hl,context_id+'-'+half)))
                            advance=all(supported(x['against_global']) and supported(x['against_base']) and
                                (x['against_residual_mean'] is None or supported(x['against_residual_mean'])) for x in row['replication'])
                        row['replicated']=advance;entry['rungs'].append(row)
                        atomic_json(d/'development.json',entry)
                        if advance:winner=dict(row,fitted=fitted);failures=0
                        else:failures+=1
                        rank*=2
                    entry['status']='complete' if failures>=2 or rank>limit else 'incomplete'
                    if winner is not None:
                        claims.append(dict(context=context_id,family=family,label=label,route=route,
                                           rank=winner['rank'],model=winner['model'],comparator=winner['comparator']))
                except (StageRefused,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
                    entry.update(status='incomplete',reason=str(error))
                    if isinstance(error,Boundary):boundary=str(error)
                finally:
                    budget.charge(context_id,time.time()-begin,entry.get('status','interrupted'))
                    ledger.append(entry);atomic_json(directory/'development.json',dict(ledger=ledger,resource_boundary=boundary))
                if boundary:break
            if boundary:break
        if boundary is None:
            atomic_json(frozen,dict(model=key,claims=claims,family_size=966,development_complete=len(ledger)==966 and all(x['status']=='complete' for x in ledger),
                                  resource_boundary=boundary,readings='R43; conditional coverage, no national sum'))
    confirmation=[]
    if claims and frozen.exists():
        # The local claim selection is frozen separately before its one test read.
        open_confirmation(store,'local_extensions','local_extensions')
        for claim in claims:
            cp=directory/claim['context']/'confirmation.json'
            if cp.exists():
                existing=json.loads(cp.read_text());require(existing['claims_sha256']==sha(frozen),'Local confirmation freeze changed')
                confirmation.append(existing);continue
            labels=np.load(root/f"{claim['family']}.npy",mmap_mode='r')
            source=context_source(store,'test',labels,claim['label'],block='local_extensions',batch_views=16)
            def load(path):
                return torch.as_tensor(np.load(path)['vectors'],device=device) if claim['route']=='content' else M.load_checkpoint(path,device)[0]
            loss_fn=content_losses if claim['route']=='content' else configuration_losses
            local_loss=loss_fn(source,state,load(claim['model']));control=loss_fn(source,state,load(claim['comparator']))
            base=local_loss.copy();base['loss']=base['base']
            a=paired(store,local_loss,base,claim['context']+'-test-base');b=paired(store,local_loss,control,claim['context']+'-test-global')
            arrangement=arrangement_comparison(store,local_loss,claim['context']+'-test')
            comparisons=[a,b]+([arrangement] if arrangement is not None else [])
            row=dict(claim,claims_sha256=sha(frozen),against_base=a,against_global=b,
                     against_residual_mean=arrangement,
                     p=max(c['p'] for c in comparisons) if all(c['p'] is not None for c in comparisons) else None,
                     individually_supported=all(supported(c) for c in comparisons))
            atomic_json(cp,row);confirmation.append(row)
    q=fdr([r['p'] if r['p'] is not None else 1 for r in confirmation])
    for row,adjusted in zip(confirmation,q):row.update(q=float(adjusted),confirmed=bool(row['individually_supported'] and adjusted<=.05))
    out=dict(model=key,registered_tests=966,development_tests=len(ledger),confirmation=confirmation,
             provisional_candidates=claims if not frozen.exists() else [],
             untested=966-len(confirmation),status='complete' if len(ledger)==966 and all(x['status']=='complete' for x in ledger) else 'partial; unfinished contexts remain unresolved',
             coverage='conditional within each context; overlapping gains are never added nationally',
             inherited_representation='conditional on frozen global model and previously registered contexts')
    atomic_json(directory/'local.json',out)
    atomic_json(store.out/'release'/'local.json',dict(path=str(directory/'local.json'),status=out['status']))
    products=[p for p in [frozen,directory/'development.json',directory/'local.json',store.out/'release'/'local.json'] if p.exists()]
    products+=list({Path(c[k]) for c in claims for k in ('model','comparator')})
    store.write_receipt('local_extensions',products,started=begun,input_files=[root/'contexts.json']+sorted(root.glob('*.npy')),
                        counts=dict(tested=len(confirmation),registered=966),extra=dict(partial=out['status']!='complete'))
    return out
