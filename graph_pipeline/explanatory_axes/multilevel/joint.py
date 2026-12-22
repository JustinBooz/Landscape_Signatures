"""Amended joint criterion and constrained W/B updates.

The visual coefficients never use GPS. Geographic data have omega*delta weight,
not kappa weight. Set-A sufficient statistics retain the full sparse atom space;
all proposals are accepted on the actual joint polynomial. At alpha=0 both W
and B are frozen and geography is strictly post-hoc.
"""
from dataclasses import dataclass,replace
import math
import numpy as np
import torch
from . import model as M
F64=torch.float64


@dataclass
class JointStats:
    visual: object
    geographic: object
    head_penalty: object


def known_batches(batches):
    """Keep missing-coordinate views in the visual stream; zero only their geographic mass."""
    for batch in batches():
        known=np.isfinite(batch.coords).all(1) if batch.coords is not None else np.zeros(len(batch.omega),bool)
        yield replace(batch,omega=np.asarray(batch.omega)*known)


def statistics(batches,state,fixed,known_fixed=None):
    """One visual and one geographic pass. fixed.S uses the frozen training means.

known_fixed.S must use exactly omega*delta and the SAME means; all-known streams
may pass fixed itself after checking their coordinate ledger. Tiny reference
problems can compute it directly; production supplies a streamed fixed operand.
"""
    visual=M.setA_stats(batches,state,'kappa',fixed=fixed,gemm=M.GEMM)
    if state.heads is None:
        return JointStats(visual,None,torch.zeros((),dtype=F64,device=state.device))
    src=lambda:known_batches(batches)
    if known_fixed is None:
        known_fixed=M.fixed_dense(src,state.mu_c,shrink=0.)
    geo=M.setA_stats(src,state,0.,theta=lambda tb,_:state.heads.f(tb.coords),fixed=known_fixed,gemm=M.GEMM)
    return JointStats(visual,geo,state.heads.penalty())


def geographic_value(stats,state):
    g=stats.geographic
    if g is None:
        return torch.zeros((),dtype=F64,device=state.device)
    W,B=state.W,state.B
    v=(W*g.S.mm(W)).sum()-2*(W*M.setA_N(g,state)).sum()+g.saa
    if state.Q:
        v=v+2*(B*g.Rc).sum()+torch.einsum('chp,cpq,chq->',B,g.Qc,B)
    return v+state.pen.lambda_f*stats.head_penalty


def objective(stats,state):
    visual=M.objective_setA(stats.visual,state)
    geo=geographic_value(stats,state)
    return dict(total=visual['total']+state.pen.alpha*state.pen.beta*geo,T=visual['T'],
                F_visual=visual['F'],F_geo=geo,F=visual['F']+state.pen.beta*geo)


def gradient_W(stats,state):
    v,g=stats.visual,stats.geographic
    a,b=float(state.pen.alpha),float(state.pen.beta)
    grad=2*((a-1)*v.S.mm(state.W)-a*M.setA_N(v,state))
    if g is not None and b:
        grad=grad+2*a*b*(g.S.mm(state.W)-M.setA_N(g,state))
    return grad


def update_W(state,stats,max_backtracks=40):
    if state.pen.alpha==0:
        val=float(objective(stats,state)['total'])
        return state,False,val,val
    g=gradient_W(stats,state)
    wt=state.W.T@g
    tangent=g-state.W@((wt+wt.T)/2)
    before=float(objective(stats,state)['total'])
    step=1.
    norm2=float((tangent*tangent).sum())
    if norm2==0:
        return state,False,before,before
    for _ in range(max_backtracks):
        W,_=M.polar(state.W-step*tangent)
        candidate=replace(state,W=W)
        after=float(objective(stats,candidate)['total'])
        if math.isfinite(after) and after<=before-1e-4*step*norm2:
            return candidate,True,before,after
        step*=.5
    return state,False,before,before


def update_B(state,stats,iters=1000,rel_stop=1e-12):
    if not state.Q or state.pen.alpha==0:
        val=float(objective(stats,state)['total'])
        return state,False,val,val
    v,g=stats.visual,stats.geographic
    beta=float(state.pen.beta)
    O,idx=M.centring_basis(state.pi)
    sp=state.pi[idx].sqrt()
    Qc=v.Qc+(beta*g.Qc if g is not None else 0.)
    Tc=v.Tc+(beta*g.Tc if g is not None else 0.)
    Rc=v.Rc+(beta*g.Rc if g is not None else 0.)
    n=len(idx);q=state.Q
    Kt=torch.zeros(n,n,q,q,dtype=F64,device=state.device)
    ii=torch.arange(n,device=state.device)
    Kt[ii,ii]=Qc[idx]
    lap,ne=M.field_laplacian(state.pi)
    if ne and state.pen.lambda_B:
        Kt+=(state.pen.lambda_B/ne)*lap[idx][:,idx][:,:,None,None]*torch.eye(q,dtype=F64,device=state.device)
    Kt/= (sp[:,None]*sp[None,:])[:,:,None,None]
    E=(torch.einsum('dh,cdq->chq',state.W,Tc)-Rc)[idx]/sp[:,None,None]
    return M.mm_fields(state,(O,idx,sp,Kt,E),lambda st:objective(stats,st)['total'],iters=iters,rel_stop=rel_stop)


def run_head_screen(store,state,cfg,provider,directory):
    from .geographic import screen
    return screen(store,state,cfg,provider,directory)


def fit_joint_heads(store, state, cache, ranks, lam, directory, chunk, budget=None):
    """Refresh a joint pass's heads from its exact current D/L on any admitted route."""
    from . import geo_heads as GH, geo_route as RT, geo_cloud as CLOUD
    check=None if budget is None else lambda:budget.check(0.)
    problem=GH.HeadProblem(cache,state,state.heads.feats,chunk=chunk,row_cache_bytes=256*2**20,check=check)
    if not CLOUD.enabled() and GH.dense_plan(problem,ranks)['route']=='dense':
        return GH.fit_rank(problem,lam,ranks,D0=state.heads.D,L0=state.heads.L,
                           stats_dir=directory/'statistics',state=directory/'fit_state')
    # Selection here is the training cache: this is an inner fitting update,
    # never a parameter choice using selection observations.
    heads,rec,_=RT.fit_any(store,state,cache,cache,state.heads.heads,ranks,lam,directory,
                           initial=state.heads,budget=budget)
    return dict(L=heads.L,D=heads.D,converged=rec['solver_converged'],reason=rec['solver_reason'],
                value=rec['fit'],trace=rec['trace'],verification=rec['verification'],
                state=rec.get('fit_state'),route=rec.get('route'))


def run_joint_trial(store,cfg,device='cpu',resume=True,*,provider=None,seed_state=None,seed_heads=None,budget=None):
    """Full-training joint trial with a checkpoint after every accepted outer pass.

Head seed manifests carry the fitted feature family and output ranks; W/B start
from the nominated full-fit visual model. Calibration/test are never opened.

Budget and recovery (user 2026-10-05 14:06: "connect the shared deadline and
checkpoint handling before that stage starts"; solver repair 2026-10-05,
"Effective budget and recovery"). `budget` is the stage's shared session
(resources.open_session); without one nothing is checked, as before. Inside a
running trial every check uses the full limit (reserve 0, as geographic._running):
every HeadProblem built here checks it at each row block, so fit_rank checks it in
every pass and every statistics-path cycle; the trial also checks it at each outer
pass boundary, before the statistics passes of a pass and before the selection
evaluation. Each head fit keeps its fit state and its reduced statistics in this
trial's directory under head_fits/pass-<n>/ (bound to the pass; the statistics are
removed once the fit has returned, its state then carries everything a rerun of the
pass needs). A BudgetInterrupted propagates resumably: no done.json, never
'failed'; trace.json records it; the rerun continues from the last accepted pass
and the head fit from its fit state. The end of the outer loop is checkpointed, so a
rerun after an interruption in the selection evaluation runs no further pass.
Objectives, rules and statuses are unchanged.
"""
    import json,time,shutil
    from pathlib import Path
    from . import config as C,fit as F,evaluate as EV,geo_heads as GH,geographic as GE
    from .resources import BudgetInterrupted
    from .store import require,atomic_json,fast_identity,same_identity,sha,log
    # As geographic._running: None without a session, else its check at the full limit (reserve 0) inside the running trial.
    check=None if budget is None else (lambda:budget.check(0.))
    for item in F.GEO_ITEMS:C.require_amendment(item,store.gen)
    require(store.gen.smoke or cfg.stream in ('fit','fitA','fitB'),'Geographic fits require a complete registered fitting population')
    provider=provider or F.StoreProvider(store,fit_batch=1024,eval_batch=1024)
    directory=F.trial_dir(store,cfg);directory.mkdir(parents=True,exist_ok=True)
    code=F.code_identity(store)
    joint_code={str(Path(m.__file__).name):sha(Path(m.__file__)) for m in (GH,GE)}
    joint_code['joint.py']=sha(Path(__file__))
    from . import geo_route as RT,geo_cloud as CLOUD,geo_multi as GM,geo_multi_fit as MF
    joint_code.update({Path(m.__file__).name:sha(Path(m.__file__)) for m in (RT,CLOUD,GM,MF)})
    identity=dict(config=cfg.as_dict(),code=code,joint_code=joint_code)
    previous_config=directory/'config.json'
    if previous_config.exists() and json.loads(previous_config.read_text()).get('joint_identity')!=identity:
        from .evidence import fresh_attempt
        directory=fresh_attempt(store,F.trials_root(store)/cfg.hash(),code)
    with F._lock(directory):
        done=directory/'done.json';checkpoint=directory/'checkpoint.pt';trace_path=directory/'trace.json'
        if resume and done.exists():
            r=json.loads(done.read_text())
            if r.get('joint_identity')==identity and all(same_identity(v) for v in r['files'].values()):
                return dict(r,dir=str(directory))
        trace=[];started=time.time();previous_seconds=0.;ended=None
        if resume and checkpoint.exists():
            state,_,extra=M.load_checkpoint(checkpoint,device)
            require(extra['identity']==identity,'Joint checkpoint binding changed; preserve it and start a distinct trial')
            trace=extra['trace'];previous_seconds=float(extra.get('seconds',0.));ended=extra.get('ended')
        else:
            if seed_state is None:
                require(cfg.init.startswith('extend:'),'A joint trial requires its frozen visual seed hash')
                state,_=F._load(F.trial_dir(store,cfg.init.split(':',1)[1])/'state.pt',device)
            else:state=seed_state
            if seed_heads is None:
                require(cfg.heads and isinstance(cfg.heads[0],dict),'Joint configuration needs a geographic seed manifest')
                if 'sha256' in cfg.heads[0]:
                    require(sha(cfg.heads[0]['checkpoint'])==cfg.heads[0]['sha256'],'Geographic seed checkpoint changed')
                seed_heads,_=GE.load_head(cfg.heads[0]['checkpoint'],device)
            state=replace(state,heads=seed_heads,pen=replace(state.pen,alpha=cfg.alpha,beta=cfg.beta,
                          lambda_a=cfg.lambda_a,lambda_q=cfg.lambda_q,lambda_B=cfg.lambda_B,lambda_f=cfg.lambda_f))
            if state.H<cfg.H:
                residual=M.data_stats(provider.moments(cfg.stream),device)
                state,extension=M.extend_rank(residual.S,state.W,cfg.H-state.H,alpha=cfg.alpha,state=state)
                atomic_json(directory/'capacity_extension.json',extension)
                require(state.H==cfg.H,'Residual capacity exhausted; unfilled directions were not padded')
                del residual
            require(state.H==cfg.H and state.Q==cfg.Q,'Joint seed/configuration dimensions differ')
        atomic_json(directory/'config.json',dict(hash=cfg.hash(),config=cfg.as_dict(),code=code,joint_identity=identity))
        source=provider.source(cfg.stream,'fit')
        moment=provider.moments(cfg.stream)
        fixed=M.data_stats(moment,device)
        known=np.isfinite(source.views[['capture_e','capture_n']].to_numpy()).all(1)
        if known.all():known_fixed=fixed
        else:
            require(store.gen.smoke,'A missing-coordinate production stream needs a separately streamed known-coordinate Gram')
            known_fixed=M.fixed_dense(lambda:known_batches(source.batches),state.mu_c,shrink=0.)
        status='converged' if trace and cfg.alpha==0 else 'unconverged'
        reason='post-hoc fit resumed' if status=='converged' else 'outer pass boundary reached'
        if ended is not None:status,reason=ended['status'],ended['reason']   # the outer loop ended before an interruption
        try:
            for iteration in range(len(trace),cfg.max_passes if ended is None else len(trace)):
                if check is not None:check()                # pass boundary: the last accepted pass is checkpointed
                log('joint',f'{cfg.hash()[:12]} outer pass {iteration+1}/{cfg.max_passes}')
                cache=GE.cache_for(store,state,cfg,cfg.stream,provider)
                ranks=[d.shape[1] for d in state.heads.D] if state.heads.D is not None else [state.H+state.Q]*len(state.heads.heads)
                # The fit state and the reduced statistics of this pass's head fit, bound to the pass (their identities also
                # bind the cache, features, chunk, ridge, ranks and D0 / L0); an interrupted fit resumes from its state.
                fits=directory/'head_fits'/f'pass-{iteration+1:03d}'
                fit=fit_joint_heads(store,state,cache,ranks,cfg.lambda_f,fits,
                                    getattr(provider,'eval_batch',2048),budget)
                shutil.rmtree(fits/'statistics',ignore_errors=True)   # scratch: a rerun of this pass resumes from the fit state
                if not fit['converged']:
                    status='unconverged';reason='head fit incomplete: '+fit['reason'];break
                heads=GH.Heads(state.heads.feats,state.H+state.Q,L=fit['L'],D=fit['D'])
                state=replace(state,heads=heads)
                if check is not None:check()                # before the statistics passes (the head fit resumes as finished)
                stats=statistics(source.batches,state,fixed,known_fixed)
                before=float(objective(stats,state)['total'])
                if not math.isfinite(before):status='failed';reason='nonfinite joint objective';break
                if trace and before>trace[-1]['J_before']+1e-8*max(abs(trace[-1]['J_before']),1e-12):
                    status='failed';reason='refreshed joint objective increased';break
                row=dict(pass_=iteration+1,J_before=before,head=fit['value'],head_trace=fit['trace'])
                if cfg.alpha>0:
                    state,bok,b0,b1=update_B(state,stats,iters=C.NUMERICS['b_mm_iters'],rel_stop=C.NUMERICS['b_mm_rel_stop'])
                    state,wok,w0,w1=update_W(state,stats)
                    row.update(B_accepted=bok,W_accepted=wok,J_after_upper_bound=w1)
                else:row.update(B_accepted=False,W_accepted=False,J_after_upper_bound=before)
                trace.append(row)
                M.save_checkpoint(checkpoint,state,extra=dict(identity=identity,trace=trace,recipe=None,seconds=previous_seconds+time.time()-started))
                # This trial's cache is reproducible scratch, not an input or frozen comparator.
                cache_path=Path(cache.a['h'].filename).parent if isinstance(cache.a['h'],np.memmap) else None
                if cache_path is not None and cache.meta['identity'].get('owner')==cfg.hash():
                    del cache
                    shutil.rmtree(cache_path)
                atomic_json(trace_path,dict(config=cfg.as_dict(),trace=trace,status='running'))
                if cfg.alpha==0:
                    status='converged';reason='post-hoc fit: visual W/B unchanged';break
                needed=int(C.CONTRACT['convergence_passes']['value'])
                if len(trace)>needed:
                    values=[r['J_before'] for r in trace[-needed-1:]]
                    changes=[abs(a-b)/max(abs(a),1e-12) for a,b in zip(values,values[1:])]
                    if all(d<float(C.CONTRACT['convergence_rel']['value']) for d in changes):
                        status='converged';reason='registered consecutive relative objective changes';break
            if ended is None and status!='failed':
                # The end of the outer loop (status, reason) with the state evaluated below, so a rerun after an
                # interruption there runs no further pass. A failed trial is not evaluated: nothing below is checked.
                M.save_checkpoint(checkpoint,state,extra=dict(identity=identity,trace=trace,recipe=None,
                                  seconds=previous_seconds+time.time()-started,ended=dict(status=status,reason=reason)))
            cons=F.constraints(state)
            if not cons['finite'] or cons['orthonormality']>F.ORTHO_TOL or max(cons['centring'],cons['whitening'])>F.CONS_TOL:
                status='failed';reason='joint constraint failure'
            evaluations={}
            if status!='failed':
                M.save_checkpoint(directory/'state.pt',state,extra=dict(identity=identity,trace=trace,recipe=None))
                if check is not None:check()                # before the selection evaluation
                summ=EV.evaluate_state(store,replace(state,heads=None),provider.source('selection','eval'),directory/'losses',device,
                                       controls=EV.CONTROLS,label=cfg.hash())
                evaluations['selection']=dict(T=summ['T'],S=summ['S'],R_T=summ['fidelity']['R_T'],
                    D_eval=summ['fidelity']['D_eval'],captures_T=summ['captures_T'],captures_S=summ['captures_S'],
                    framing_baseline=summ['fidelity']['framing_baseline'],files=summ['files'],
                    summary=str(directory/'losses'/'selection_summary.json'))
                selection=GE.cache_for(store,state,cfg,'selection',provider)
                pp=GH.HeadProblem(selection,state,state.heads.feats,chunk=getattr(provider,'eval_batch',2048),check=check)
                losses=pp.row_losses(state.heads)
                from .store import atomic_npy
                atomic_npy(directory/'losses'/'selection_G.npy',losses)
                evaluations['geography']=GE.Comparisons(store,selection).compare(losses,selection.a['d1'])
        except BudgetInterrupted as error:
            # Resumable: the accepted passes, the head fit's state and its statistics are on disk; no trial result is written.
            if error.checkpoint is None and checkpoint.exists():error.checkpoint=str(checkpoint)
            atomic_json(trace_path,dict(config=cfg.as_dict(),trace=trace,status='budget_interrupted',resumable=True,
                                        reason=str(error),checkpoint=error.checkpoint,accepted_passes=len(trace)))
            log('joint',f'{cfg.hash()[:12]} budget interrupted after {len(trace)} accepted passes (resumable): {error}')
            raise
        atomic_json(trace_path,dict(config=cfg.as_dict(),trace=trace,status=status,reason=reason))
        result=dict(hash=cfg.hash(),config=cfg.as_dict(),code=code,joint_identity=identity,status=status,
            converged=status=='converged',reason=reason,passes=len(trace),fit=dict(constraints=cons),eval=evaluations,
            gpu_seconds=previous_seconds+time.time()-started,completed=time.time(),
            files={str(p.relative_to(directory)):fast_identity(p,full=False)
                   for p in [directory/'state.pt',directory/'trace.json',*(directory/'losses').glob('*')]
                   if p.is_file()},
            claims_frozen=False,calibration_accessed=False,test_accessed=False)
        atomic_json(done,result)
        if status!='failed' and cfg.alpha>0:
            # Selection losses are immutable evidence; their recreatable atom cache is scratch.
            cp=Path(selection.a['h'].filename).parent if isinstance(selection.a['h'],np.memmap) else None
            if cp is not None and selection.meta['identity'].get('owner')==cfg.hash():
                shutil.rmtree(cp)
        return dict(result,dir=str(directory))


def run_resilient_joint(store,cfg,device,provider,*,budget=None):
    """Retry only CUDA allocation failures at smaller batches, same model/data. `budget` (the stage's shared session) is
    passed to run_joint_trial; its BudgetInterrupted propagates (resumable), never retried here."""
    import gc,time,json
    from .store import atomic_json,log
    from . import fit as F
    path=F.trial_dir(store,cfg)/'memory_retries.json'
    events=json.loads(path.read_text()) if path.exists() else []
    while True:
        try:
            return run_joint_trial(store,cfg,device,provider=provider,budget=budget)
        except torch.cuda.OutOfMemoryError as error:
            old=(provider.fit_batch,provider.eval_batch)
            if old==(1,1):raise
            message=str(error)[:1000]
        provider._src.clear();gc.collect();torch.cuda.empty_cache()
        provider.fit_batch=max(1,old[0]//2);provider.eval_batch=max(1,old[1]//2)
        events.append(dict(time=time.time(),trial=cfg.hash(),old_batches=old,
            batches=[provider.fit_batch,provider.eval_batch],error=message,model_and_population_unchanged=True))
        atomic_json(path,events)
        log('joint',f'CUDA allocation retry at batches {provider.fit_batch}/{provider.eval_batch}; unchanged model/data')
