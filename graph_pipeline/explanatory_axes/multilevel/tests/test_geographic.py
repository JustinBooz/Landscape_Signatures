"""Cache roundtrip and full-population head fitting on tiny retained sparse fields; the reduced L solver, checkpoint
correctness and the cooperative budget of the geographic-solver repair (v2/multilevel_geographic_solver_repair_20261005.md),
with the regressions of its second round (2026-10-05: per-row whitening, scaled zero-rhs detection, fresh checks of reused
fits, non-finite incumbents, routing memory, row-code identities, condition-estimate labels, no D step after an incomplete
L solve, checkpoint snapshots, CG restarts under the memo, ledger reporting and the budget reserve policy), and the
statistics path of its third round (dense-routed fits cycle from the reduced statistics; streamed verification at cycle 0
and at the end; the streamed loop stays available as route='streamed' and is the CG route), and the start reuse of head
fits without a prior (init reuse 2026-10-05: fit_rank's own starting directions computed once for every ridge), stored
only when two independent computations agree (start guard 2026-10-05)."""
import contextlib
import functools
import hashlib
import importlib.util
import json
import math
import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch
from explanatory_axes.multilevel import geographic as G,fit as F,model as M
from explanatory_axes.multilevel import config as C,geo as GEO,geo_heads as GH,geo_local as GL,resources as R,synth_engine as SE
from .test_fit import lab
DEVICES=['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))]
F64=torch.float64


def test_cache_features_fit_and_resume(lab,monkeypatch):
    cfg=F.TrialConfig(stream='dev',H=4).canonical()
    rec=F.run_trial(lab.store,cfg,provider=lab.prov,controls=())
    state,_=F.load_state(lab.store,cfg)
    cache=G.cache_for(lab.store,state,cfg,'dev',lab.prov)
    other=G.cache_for(lab.store,state,cfg,'selection',lab.prov)
    reloaded=G.cache_for(lab.store,state,cfg,'dev',lab.prov)
    assert cache.N==30 and other.N==16
    np.testing.assert_array_equal(cache.a['h'],reloaded.a['h'])
    features,proof=G.feature_for(lab.store,cache,15000.,lab.tmp/'features')
    assert proof['final']['ok']
    hs,result,loss=G.head_fit(lab.store,state,cache,other,[features],[4],.01,lab.tmp/'fit')
    assert result['solver_converged'] and np.isfinite(loss).all()
    assert result['solver_status']=='converged' and result['trace'][0]['cg']['route']=='dense'
    assert result['trace'][0]['cg']['streamed_residual']<=1e-10
    assert result['route']=='statistics' and result['cycle_cap']==GH.STATS_CYCLES and result['verification']['passed']
    assert json.loads((lab.tmp/'fit'/'result.json').read_text())['verification']['objective_gap']<=1e-9
    hs2,r2,l2=G.head_fit(lab.store,state,cache,other,[features],[4],.01,lab.tmp/'fit')
    assert r2['reused'] and r2['reuse_check']['fresh_residual']<=1e-10
    np.testing.assert_array_equal(loss,l2)
    torch.testing.assert_close(hs.f(torch.as_tensor(other.a['coords'])),hs2.f(torch.as_tensor(other.a['coords'])))
    # a budget interruption inside a head fit writes no result; the resumed fit equals the uninterrupted one
    clock=Clock();s1=session(lab.tmp/'budget',clock,limit=6.)
    with pytest.raises(R.BudgetInterrupted):
        G.head_fit(lab.store,state,cache,other,[features],[4],.02,lab.tmp/'fit2',budget=ticking(s1,clock))
    s1.close('budget_interrupted')
    assert not (lab.tmp/'fit2'/'result.json').exists() and list((lab.tmp/'fit2').glob('fit_state.*.pt'))
    s2=session(lab.tmp/'budget',clock,limit=1e9)
    hs3,r3,l3=G.head_fit(lab.store,state,cache,other,[features],[4],.02,lab.tmp/'fit2',budget=ticking(s2,clock))
    s2.close()
    ref,rr,lr=G.head_fit(lab.store,state,cache,other,[features],[4],.02,lab.tmp/'fit3')
    assert r3['solver_converged'] and not r3.get('reused')
    np.testing.assert_allclose(l3,lr,rtol=1e-12,atol=1e-14)
    assert json.loads((lab.tmp/'budget'/'resources.json').read_text())['seconds']==clock.t
    # a cache recorded under an earlier module identity is reused only when its cache-building code equals the running one
    code0=cache.meta['identity']['code']
    assert code0==GH.CACHE_CODE
    monkeypatch.setattr(GH,'CACHE_CODE','x'*64);monkeypatch.setattr(GH,'CACHE_CODE_LEGACY',{code0:'x'*64})
    legacy=G.cache_for(lab.store,state,cfg,'dev',lab.prov)
    assert legacy.meta['identity']['code']==code0 and np.array_equal(legacy.a['h'],cache.a['h'])
    monkeypatch.setattr(GH,'CACHE_CODE_LEGACY',{code0:'y'*64})
    assert G.cache_for(lab.store,state,cfg,'dev',lab.prov).meta['identity']['code']=='x'*64


# ============================================================================================================ fixtures
class Clock:
    """A test clock: time moves only at checks (ticking), so every budget boundary lands at a known block."""
    def __init__(self):self.t=0.
    def __call__(self):return self.t


def session(path,clock,limit):
    return R.Session(Path(path)/'resources.json',path,limit_seconds=limit,clock=clock,heartbeat_s=None,reserve_bytes=0,
                     every_s=1e18)


def ticking(s,clock):
    """The session with one test second per check (the session itself is unchanged)."""
    class T:
        def check(self,*a,**k):
            clock.t+=1.;return s.check(*a,**k)
        def __getattr__(self,name):return getattr(s,name)
    return T()


def on_device(host,device):
    """The state's tensors moved unchanged to `device` (no recomputation)."""
    return M.State(*(t.to(device) for t in (host.W,host.B,host.mu_c,host.mu,host.pi)),host.pen)


def problem_of(level,Q,device='cpu',chunk=5,lengths=(1000.,3000.),heads=None):
    """Mixed footprints (1..64 cells), unequal views per capture (1..3), one capture without a coordinate and two
    overlapping local heads with sparse window rows. The state and the cache are built on the CPU (the cache builder's
    float32 coefficient products and atomic sums are its own, not the solver's: on CUDA they differ with batch shapes);
    the state's tensors are moved unchanged to `device`, where the features, operator and solver run. `heads` (on
    `device`) are shared when given."""
    batch=SE.make_batch(seed=56,n_captures=12,D=16,max_views=3,missing_coord=1)
    host=SE.make_state([batch],H=4,Q=Q,device='cpu')
    gen=C.generation(C.GEN_SMOKE,placeholder_amendments=True)
    kw=dict(level='capture',capture_ids=batch.capture) if level=='capture' else dict(level='view')
    cache=GH.build_cache([batch],host,dtype=np.float64,gen=gen,**kw)
    state=on_device(host,device)
    if heads is None:
        xy=torch.as_tensor(batch.coords,dtype=F64,device=device)
        om=torch.as_tensor(batch.omega,dtype=F64,device=device)
        known=torch.isfinite(xy).all(1)
        heads=[GL.LocalBuilder(xy[known].cpu().numpy(),l,landmarks=4,pool=8,device=device).head().fit_centring(xy,om)
               for l in lengths]
    return state,cache,GH.HeadProblem(cache,state,heads,chunk=chunk)


def directions(K,ranks,device='cpu',seed=7):
    return [SE.random_orthonormal(K,r,seed=seed+b,device=device) for b,r in enumerate(ranks)]


def materialized(rp,lam):
    """The streamed operator as a dense matrix (one operator call per unknown)."""
    sizes=rp.p.feats.sizes
    n=sum(m*r for m,r in zip(sizes,rp.ranks))
    eye=torch.eye(n,dtype=F64,device=rp.p.dev)
    return torch.stack([GH._flat(rp.operator(GH._unflat(eye[k],sizes,rp.ranks),lam)) for k in range(n)],1)


def lab_fit_setup(lab):
    cfg=F.TrialConfig(stream='dev',H=4).canonical()
    F.run_trial(lab.store,cfg,provider=lab.prov,controls=())
    state,_=F.load_state(lab.store,cfg)
    cache=G.cache_for(lab.store,state,cfg,'dev',lab.prov)
    other=G.cache_for(lab.store,state,cfg,'selection',lab.prov)
    feats,_=G.feature_for(lab.store,cache,15000.,lab.tmp/'features')
    return state,cache,other,feats


# ============================================================================================================ reduced L
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('Q',[0,2])
def test_reduced_L_known_answer(device,Q):
    """Statistics-assembled products, rhs, solution and objective equal the streamed operator's (repair acceptance 1) at
    view and capture level. Both caches are built on the CPU and the shared features run on `device`, so the cross-level
    comparison tests the solver, not the cache builder (round 2: on CUDA the builder's float32 products made the two
    caches' h differ by about 6e-8). The recorded condition estimates (round 2: labelled) are lower bounds within a factor
    10 of the exact 1-norm condition numbers of A and of the equilibrated S A S."""
    lam,out,heads=1e-3,{},None
    for level in ('view','capture'):
        state,cache,problem=problem_of(level,Q,device,heads=heads)
        heads=problem.feats.heads
        rp=GH.RankProblem(problem,directions(state.H+state.Q,(2,3),device))
        st=GH.reduced_stats(problem)
        A,b=GH.reduced_system(st,rp,lam)
        n,sizes=A.shape[0],problem.feats.sizes
        Aop=materialized(rp,lam)
        scale=float(Aop.abs().max())
        assert n==2*sizes[0]+3*sizes[1] and float((A-Aop).abs().max())<=1e-12*scale
        assert float((A-A.T).abs().max())<=1e-12*scale
        rhs=GH._flat(rp.rhs())
        assert float((b-rhs).norm())<=1e-12*float(rhs.norm())
        torch.testing.assert_close(torch.cat(problem.rhs(),0),st['C'],rtol=1e-11,atol=1e-15)
        L,info=GH.LSolver(problem,lam)(GH.RankProblem(problem,rp.D))
        assert info['route']=='dense' and info['converged'] and info['streamed_residual']<=1e-10
        assert info['factorization']=='cholesky' and info['symmetry_error']<=1e-12 and 'condition_estimate' not in info
        As=0.5*(A+A.T);s=As.diagonal().rsqrt()
        for key,X in (('condition_estimate_A',As),('condition_estimate_equilibrated',s[:,None]*As*s[None,:])):
            exact=float(X.abs().sum(0).max())*float(torch.linalg.inv(X).abs().sum(0).max())
            assert exact/10.<=info[key]<=exact*(1.+1e-9),(key,info[key],exact)
        x=GH._flat(L)
        E=rp.value(L,lam)['E']
        assert abs(E-(st['sd1']-2.*float(b@x)+float(x@(A@x))))<=1e-12*max(1.,abs(E))
        assert abs(info['objective']-E)<=1e-13*max(1.,abs(E)) and info['objective']<=info['objective_incumbent']
        out[level]=(A,b,x)
    for a,c in zip(out['view'],out['capture']):
        torch.testing.assert_close(a,c,rtol=1e-9,atol=1e-12)


@pytest.mark.parametrize('device',DEVICES)
def test_reduced_statistics_whiten_each_row_block(device):
    """Round 2: the statistics whiten every block of feature rows before accumulating. With an ill-conditioned global head
    (cond(R) above 1e3) the assembled matrix agrees with the streamed operator to 5e-14 of its largest entry; whitening the
    kernel-domain sums once at the end missed by about 2e-13 (the same mathematics, rounding amplified by cond(R))."""
    batch=SE.make_batch(seed=5,n_captures=40,D=16,max_views=3,missing_coord=1)
    host=SE.make_state([batch],H=4,Q=2,device='cpu')
    gen=C.generation(C.GEN_SMOKE,placeholder_amendments=True)
    cache=GH.build_cache([batch],host,dtype=np.float64,gen=gen,level='capture',capture_ids=batch.capture)
    state=on_device(host,device)
    xy=torch.as_tensor(batch.coords,dtype=F64,device=device)
    om=torch.as_tensor(batch.omega,dtype=F64,device=device)
    known=torch.isfinite(xy).all(1)
    pool=torch.as_tensor(np.unique(xy[known].cpu().numpy(),axis=0),dtype=F64,device=device)
    idx,_,_=GEO.landmarks_fpt(pool,24,start=0)
    head=GEO.NystromFeatures(pool[idx],150000.).fit_centring(xy,om)
    assert float(torch.linalg.cond(head.R))>1e3
    problem=GH.HeadProblem(cache,state,[head],chunk=7)
    rp=GH.RankProblem(problem,directions(6,(3,),device,seed=11))
    st=GH.reduced_stats(problem)
    A,_=GH.reduced_system(st,rp,1e-6)
    Aop=materialized(rp,1e-6)
    assert float((A-Aop).abs().max())<=5e-14*float(Aop.abs().max())
    assert st['meta']['whitening']=='per row block'


def test_reduced_L_dispatch_reuse_and_zero_rhs(monkeypatch,tmp_path):
    """On the streamed route every L solve (each cycle, the final refresh after a D change, RankProblem.solve_L) goes
    through LSolver; one statistics pass serves all of them and, from its checkpoint, another ridge; on the statistics path
    (round 3) LSolver solves cycle 0 and the final refresh only, from the same reused statistics; an exactly zero rhs
    gives L = 0."""
    state,cache,problem=problem_of('capture',2)
    calls,passes=[],[]
    real,stats=GH.LSolver.__call__,GH.reduced_stats
    monkeypatch.setattr(GH.LSolver,'__call__',lambda self,rp,x0=None:calls.append(real(self,rp,x0)) or calls[-1])
    monkeypatch.setattr(GH,'reduced_stats',lambda *a,**k:passes.append(1) or stats(*a,**k))
    fit=GH.fit_rank(problem,1e-3,[2,3],cycles=6,rel_stop=1.,stats_dir=tmp_path,route='streamed')
    assert fit['converged'] and any(t.get('final_L') for t in fit['trace']) and len(calls)==len(fit['trace'])
    assert all(i['route']=='dense' and i['converged'] and i['streamed_residual']<=1e-10 for _,i in calls)
    assert len(passes)==1 and fit['statistics']['rows']==cache.N and not fit['statistics']['reused']
    other=GH.fit_rank(problem,1e-1,[2,3],cycles=2,stats_dir=tmp_path,route='streamed')
    assert other['statistics']['reused']
    L,info=GH.RankProblem(problem,fit['D']).solve_L(1e-3)
    assert info['route']=='dense' and info['converged'] and len(calls)==len(fit['trace'])+len(other['trace'])+1
    n=len(calls)
    st=GH.fit_rank(problem,1e-3,[2,3],rel_stop=1e-4,stats_dir=tmp_path)
    assert st['route']=='statistics' and st['converged'] and st['statistics']['reused'] and st['cycles']>=2
    assert len(calls)==n+2 and st['trace'][-1].get('final_L') and st['trace'][0]['cg']['route']=='dense'
    assert all('cg' not in t for t in st['trace'][1:-1]) and st['verification']['passed']
    zero=GH.HeadCache(cache.level,dict(cache.a,h=np.zeros_like(cache.a['h'])),cache.meta)
    zp=GH.HeadProblem(zero,state,problem.feats,chunk=5)
    rp=GH.RankProblem(zp,fit['D'])
    L,info=GH.LSolver(zp,1e-3)(rp,[torch.ones_like(x) for x in fit['L']])
    assert info['route']=='zero_rhs' and info['converged'] and all(float(x.abs().max())==0. for x in L)


@pytest.mark.parametrize('device',DEVICES)
def test_tiny_rhs_is_never_taken_for_zero(device,monkeypatch):
    """Round 2: a nonzero rhs whose squared norm underflows (h scaled by 1e-200) is not the zero-rhs route. verify_L judges
    L = 0 by its true relative residual 1; the dense route solves the system (1e-200 times the unscaled solution); the
    matrix-free route, whose recursion underflows, ends numerically incomplete instead of claiming convergence."""
    state,cache,problem=problem_of('capture',2,device)
    D=directions(6,(2,3),device)
    L1,i1=GH.RankProblem(problem,D).solve_L(1e-3)
    assert i1['converged']
    tiny=GH.HeadCache(cache.level,dict(cache.a,h=np.asarray(cache.a['h'])*1e-200),cache.meta)
    tp=GH.HeadProblem(tiny,state,problem.feats,chunk=5)
    rp=GH.RankProblem(tp,D)
    rhs=rp.rhs()
    assert float(sum(float((v*v).sum()) for v in rhs))==0. and max(float(v.abs().max()) for v in rhs)>0.
    L,info=GH.LSolver(tp,1e-3)(rp)
    assert info['route']=='dense' and info['converged'] and info['streamed_residual']<=1e-10
    assert GH.verify_L(rp,[torch.zeros_like(v) for v in L1],1e-3)==pytest.approx(1.,rel=1e-12)
    ref=GH._flat(L1)*1e-200
    assert float((GH._flat(L)-ref).abs().max())<=1e-10*float(ref.abs().max())
    monkeypatch.setattr(GH,'DENSE_BYTES',0)
    rp=GH.RankProblem(tp,D)
    L,info=GH.LSolver(tp,1e-3)(rp)
    assert info['route']=='cg' and not info['converged'] and info['status']=='numerically_incomplete'
    assert info['streamed_residual']==pytest.approx(GH.verify_L(rp,L,1e-3),rel=1e-9)


def test_dense_solve_is_judged_by_the_streamed_operator(monkeypatch):
    """A small assembly error is corrected by refinement against the streamed operator; a gross one leaves the candidate
    numerically incomplete with its diagnostics (the dense residual alone cannot certify); an asymmetric matrix is
    refused before factorization; nothing adds jitter or changes the ridge."""
    state,cache,problem=problem_of('capture',2)
    D=directions(6,(2,3))
    real,lam=GH.reduced_system,1e-3
    def broken(scale,mode):
        def f(st,rp,lam):
            A,b=real(st,rp,lam)
            eye=lam*torch.eye(A.shape[0],dtype=F64)
            off=A-torch.diag(torch.diagonal(A))
            if mode=='nan':
                A=A.clone();A[1,0]=float('nan')
                return A,b
            return dict(off=A+scale*off,data=(A-eye)*scale+eye,skew=A+scale*torch.triu(off))[mode],b
        return f
    def solve(scale,mode):
        monkeypatch.setattr(GH,'reduced_system',broken(scale,mode))
        return GH.LSolver(problem,lam)(GH.RankProblem(problem,D))[1]
    info=solve(1e-6,'off')                                           # small: corrected against the streamed operator
    assert info['converged'] and info['dense_residual']<=1e-14 and info['refinement'][0]>1e-10>=info['refinement'][-1]
    info=solve(4.,'data')                                            # gross but positive definite: refinement stalls
    assert not info['converged'] and info['status']=='numerically_incomplete' and info['factorization']=='cholesky'
    assert info['dense_residual']<=1e-14 and info['streamed_residual']>1e-10 and len(info['refinement'])<=GH.REFINE_STEPS+1
    info=solve(.5,'off')                                             # not positive definite: no jitter, no ridge change
    assert not info['converged'] and info['factorization'].startswith('not positive definite')
    info=solve(1e-6,'skew')                                          # asymmetric: refused before factorization
    assert not info['converged'] and info['factorization'].startswith('refused: asymmetric')
    info=solve(0.,'nan')                                             # non-finite: refused before factorization
    assert not info['converged'] and info['factorization']=='refused: non-finite reduced system' and not info['finite']


def test_matrix_free_route_verifies_freshly(monkeypatch):
    """Large systems keep CG; its result is accepted only on the fresh streamed residual, so a stale solution reported as
    converged is refused (repair: the same true-residual check for CG and cached solutions)."""
    state,cache,problem=problem_of('capture',2)
    monkeypatch.setattr(GH,'DENSE_BYTES',0)
    D=directions(6,(2,2),seed=11)
    good,info=GH.RankProblem(problem,D).solve_L(.02,maxiter=4000)
    assert info['route']=='cg' and info['converged'] and info['streamed_residual']<=1e-10
    monkeypatch.setattr(GH,'cg_blocks',lambda mv,rhs,*a:([x.clone() for x in good],dict(converged=True,iterations=4,rel_residual=1e-17)))
    L,info=GH.RankProblem(problem,D).solve_L(.2)
    assert not info['converged'] and info['status']=='numerically_incomplete' and info['streamed_residual']>1e-6


@pytest.mark.parametrize('route',['dense','cg'])
def test_nonfinite_incumbent_is_judged_on_the_fresh_residual(route,monkeypatch):
    """Round 2: a non-finite warm start (a corrupted checkpoint) has no comparable objective, so a solve meeting its fresh
    residual with a finite objective is converged and records that the incumbent was non-finite; CG does not start from
    it."""
    state,cache,problem=problem_of('capture',2)
    if route=='cg':monkeypatch.setattr(GH,'DENSE_BYTES',0)
    D=directions(6,(2,2),seed=11)
    x0=[torch.full((m,2),float('nan'),dtype=F64) for m in problem.feats.sizes]
    L,info=GH.RankProblem(problem,D).solve_L(.02,x0=x0,maxiter=4000)
    assert info['route']==route and info['converged'] and info['status']=='converged' and info['streamed_residual']<=1e-10
    assert not info['objective_incumbent_finite'] and math.isnan(info['objective_incumbent'])
    assert 'non-finite' in info['objective_check'] and math.isfinite(info['objective'])
    assert all(bool(torch.isfinite(v).all()) for v in L)
    if route=='cg':
        assert info['warm_start']=='discarded: non-finite'


@pytest.mark.parametrize('route',['auto','streamed'])
@pytest.mark.parametrize('scale,returned',[(.1,'incumbent'),(4.,'candidate')])
def test_incomplete_L_solve_never_feeds_a_D_step(monkeypatch,scale,returned,route):
    """Round 2: fit_rank checks the L solve before the D step. A grossly wrong assembled system (its data part scaled)
    leaves the first solve numerically incomplete: the fit ends at once without any D step, D stays at its start, and the
    returned L is the one of the candidate and the incumbent (L = 0) with the lower directly evaluated objective. Round 3:
    the same on the statistics path, whose cycle 0 is LSolver's streamed-verified solve."""
    state,cache,problem=problem_of('capture',2)
    real=GH.reduced_system
    def broken(st,rp,lam):
        A,b=real(st,rp,lam)
        eye=lam*torch.eye(A.shape[0],dtype=F64)
        return (A-eye)*scale+eye,b
    monkeypatch.setattr(GH,'reduced_system',broken)
    steps,realD=[],GH.RankProblem.step_D
    monkeypatch.setattr(GH.RankProblem,'step_D',lambda self,*a,**k:steps.append(1) or realD(self,*a,**k))
    D0=directions(6,(2,3))
    fit=GH.fit_rank(problem,1e-3,[2,3],D0=D0,cycles=4,route=route)
    assert fit['route']==('statistics' if route=='auto' else 'streamed')
    assert not fit['converged'] and fit['reason']=='L solve numerically incomplete' and not steps
    assert len(fit['trace'])==1 and fit['cycles']==1
    t=fit['trace'][0]
    assert t['d_accepted']==0 and t['E_after_D'] is None and t['L_returned']==returned and not t['cg']['converged']
    for a,c in zip(fit['D'],D0):
        torch.testing.assert_close(a,c,rtol=0.,atol=0.)
    E=GH.RankProblem(problem,D0).value(fit['L'],1e-3)['E']
    assert E==pytest.approx(min(t['cg']['objective'],t['cg']['objective_incumbent']),rel=1e-12)
    assert t['E_after_L']==pytest.approx(E,rel=1e-12)
    if returned=='incumbent':
        assert all(float(x.abs().max())==0. for x in fit['L'])


# ============================================================================================================ routing
def test_dense_plan_budgets_the_measured_peak():
    """Round 2: the routing estimate budgets 6 n^2 for the dense solve (measured peak about 5.1 n^2 with the resident
    matrix) plus the per-block temporaries of the assembly, the statistics and the row-block temporaries."""
    state,cache,problem=problem_of('capture',2)
    m1,m2=problem.feats.sizes
    n,nmax,m,K=2*m1+3*m2,max(2*m1,3*m2),m1+m2,state.H+state.Q
    plan=GH.dense_plan(problem,[2,3])
    assert plan['unknowns']==n and plan['route']=='dense' and plan['bytes']>=8*(6*n*n+3*nmax*nmax)
    parts=plan['bytes_by_part']
    assert plan['bytes']==sum(parts.values())
    assert parts['solve']==8*6*n*n and parts['assembly']==8*(3*nmax*nmax+64*(max(m1,m2)**2+3**2))
    assert parts['statistics']==8*(2*65*m*m+m*K)
    q0=GH.dense_plan(problem_of('capture',0)[2],[2,3])['bytes_by_part']
    assert q0['assembly']==8*3*nmax*nmax


@pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA')
def test_dense_solve_peak_memory_is_within_its_budget():
    """Round 2, measured on the device: the peak memory of _dense_solve, the caller's matrix included, stays within the 6
    n^2 that dense_plan budgets for it (before the round, whole-matrix temporaries peaked at 7.25 n^2 on the 5090); the
    solution and both condition estimates are unchanged by the lean implementation, and a non-finite matrix is refused
    on the device."""
    n=1500
    g=torch.Generator().manual_seed(4)
    X=torch.randn(n,n,generator=g,dtype=F64)
    A=(X@X.T/n+1e-3*torch.eye(n,dtype=F64)).cuda()
    b=torch.randn(n,generator=g,dtype=F64).cuda()
    del X
    w=torch.eye(4,dtype=F64,device='cuda')                           # one-time library workspaces (cuBLAS keeps about 33 MB
    float((torch.linalg.cholesky_ex(w)[0]@(A[:4,:4]@b[:4])).sum())   # from its first product) are not part of the solve
    torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    base=torch.cuda.memory_allocated()-8*n*n                         # everything resident except the matrix
    x,diag,solve,S=GH._dense_solve(A,b)
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()-base
    print(f'dense solve peak on {torch.cuda.get_device_name()}: {peak/(8*n*n):.2f} n^2 (budget 6 n^2)')
    assert diag['factorization']=='cholesky' and diag['dense_residual']<=1e-12
    assert peak<=8*6*n*n,peak/(8*n*n)
    ref=torch.linalg.solve(0.5*(A+A.T),b)
    assert float((x-ref).abs().max())<=1e-10*float(ref.abs().max())
    exact=float(S.abs().sum(0).max())*float(torch.linalg.inv(S).abs().sum(0).max())
    assert exact/10.<=diag['condition_estimate_A']<=exact*(1.+1e-9)
    A[3,7]=float('nan')
    assert GH._dense_solve(A,b)[1]['factorization']=='refused: non-finite reduced system'


# ============================================================================================================ identities
def test_statistics_fit_states_and_results_bind_the_feature_row_code(tmp_path,monkeypatch):
    """Round 2: reduced statistics, fit states and head-fit results are keyed by the code of the feature rows (sha256 of
    geo_local.py and geo.py) besides the solver code; under another row code nothing is reused."""
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert GH.ROW_CODE==dict(geo_local=sha(GL.__file__),geo=sha(GEO.__file__))
    state,cache,problem=problem_of('capture',2)
    st=GH.reduced_stats(problem,tmp_path/'stats')
    assert not st['meta']['reused'] and GH.reduced_stats(problem,tmp_path/'stats')['meta']['reused']
    ck=GH.FitCheckpoint(tmp_path/'fit_state',problem,1e-3,[2,3],None,None,{})
    assert GH.stats_identity(problem)['row_code']==GH.ROW_CODE and ck.identity['row_code']==GH.ROW_CODE
    named=GH.HeadCache(cache.level,cache.a,dict(cache.meta,identity=dict(name='test cache')))
    fid=G.fit_identity(named,named,problem.feats.heads,[2,3],1e-3,'p')
    assert fid['row_code']==GH.ROW_CODE
    monkeypatch.setattr(GH,'ROW_CODE',dict(GH.ROW_CODE,geo_local='0'*64))
    other=GH.reduced_stats(problem,tmp_path/'stats')
    assert not other['meta']['reused'] and other['meta']['key']!=st['meta']['key']
    assert GH.FitCheckpoint(tmp_path/'fit_state',problem,1e-3,[2,3],None,None,{}).path!=ck.path
    assert G.fit_identity(named,named,problem.feats.heads,[2,3],1e-3,'p')!=fid


# ============================================================================================================ memo
def memo_module():
    spec=importlib.util.spec_from_file_location('mlaxes_cgmemo_20261004',C.OO/'mlaxes_cgmemo_20261004.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_memo_never_accepts_a_stale_completed_solve(tmp_path,monkeypatch):
    """Identical rhs with a different SPD operator and a slightly perturbed rhs are solved, never served the stored
    result (the October 5 reproduction); an interrupted solve resumes into a freshly verified solution; earlier-version
    saves are untouched and a tiny nonzero rhs is never taken for zero (the memo self-test); the production shape through
    RankProblem on the matrix-free route."""
    CG=memo_module()
    monkeypatch.setattr(tempfile,'tempdir',str(tmp_path))
    CG.selftest()
    res=lambda op,x,b:float((b[0]-op(x)[0]).norm()/b[0].norm())
    b=[torch.tensor([[1.],[2.]],dtype=F64)]
    A1=lambda X:[torch.tensor([[1.],[2.]],dtype=F64)*X[0]]
    A2=lambda X:[torch.tensor([[2.],[4.]],dtype=F64)*X[0]]
    m=CG.CGMemo(tmp_path/'memo',every_s=0.,log=lambda s:None).install()
    try:
        x1,i1=GH.cg_blocks(A1,b,None,1e-10,None,None)
        x2,i2=GH.cg_blocks(A2,b,None,1e-10,None,None)
        bp=[b[0]+torch.tensor([[1e-7],[0.]],dtype=F64)]
        x3,i3=GH.cg_blocks(A1,bp,None,1e-10,None,None)
        bt=[torch.tensor([[1e-200],[2e-200]],dtype=F64)]                # squared norm underflows to 0 (round 2)
        x4,i4=GH.cg_blocks(A1,bt,None,1e-10,None,None)
        state,cache,problem=problem_of('capture',2)
        monkeypatch.setattr(GH,'DENSE_BYTES',0)
        rp=GH.RankProblem(problem,directions(6,(2,2),seed=5))
        La,ia=rp.solve_L(.02,maxiter=4000)
        Lb,ib=rp.solve_L(.2,maxiter=4000)
    finally:m.uninstall()
    assert i1['converged'] and i2['converged'] and res(A2,x2,b)<=1e-10
    torch.testing.assert_close(x2[0],torch.tensor([[.5],[.5]],dtype=F64))
    assert i3['converged'] and res(A1,x3,bp)<=1e-10
    true4=float(((bt[0]-A1(x4)[0])*1e200).norm()/(bt[0]*1e200).norm())   # rescaled: no underflow in the check itself
    assert not i4.get('zero_rhs') and (true4<=1e-10 if i4['converged'] else i4['fresh_residual']==pytest.approx(true4))
    assert ia['converged'] and ib['converged'] and GH.verify_L(rp,Lb,.2)<=1e-10
    assert max(float((a-c).abs().max()) for a,c in zip(La,Lb))>1e-6


def test_memo_keeps_the_lsolver_restart(tmp_path,monkeypatch):
    """Round 2: with the checkpoint memo serving cg_blocks, a CG run that claims tol on its recursive residual but misses
    the fresh one is restarted from its iterate (the memo's own fresh 'converged' flag does not end LSolver's restart
    loop). The operator carries a seeded 1e-9 relative perturbation during the first memo call only."""
    CG=memo_module()
    state,cache,problem=problem_of('capture',2)
    monkeypatch.setattr(GH,'DENSE_BYTES',0)
    D=directions(6,(2,2),seed=11)
    real=GH.RankProblem.operator
    g=torch.Generator().manual_seed(0)
    noisy=dict(on=True)
    def op(self,Ls,lam):
        out=real(self,Ls,lam)
        return [o+1e-9*o.abs().max()*torch.randn(o.shape,dtype=F64,generator=g) for o in out] if noisy['on'] else out
    monkeypatch.setattr(GH.RankProblem,'operator',op)
    memo=CG.CGMemo(tmp_path/'memo',every_s=1e9,log=lambda s:None)
    def served(*a,**k):
        try:return CG.CGMemo.__call__(memo,*a,**k)
        finally:noisy['on']=False
    monkeypatch.setattr(GH,'cg_blocks',served)
    L,info=GH.RankProblem(problem,D).solve_L(.02,maxiter=4000)
    first=info['runs'][0]
    assert first['iterations']<4000 and not first['converged'] and first['fresh_residual']>1e-10
    assert len(info['runs'])>=2 and info['converged'] and info['streamed_residual']<=1e-10


# ============================================================================================================ budget
HOOKS=dict(statistics=(GH,'reduced_stats',1,2),verification=(GH.RankProblem,'operator',1,2),
           final_refresh=(GH.LSolver,'__call__','last',3))


@pytest.mark.parametrize('where',list(HOOKS))
def test_budget_interruption_resumes_without_loss_or_double_charge(tmp_path,monkeypatch,where):
    """A boundary inside the statistics pass, inside the first L verification or inside the final L refresh after the
    last D step propagates resumably (never a converged fit); the resumed fit equals the uninterrupted one with the same
    trace (round 2: the state saved before the refresh is a snapshot, so the last cycle's record is neither in it nor
    duplicated on resume), the statistics resume bitwise from their completed rows, and the accounting sums both
    sessions exactly, nested units included (repair acceptance 3). The streamed route (round 3: route='streamed', the
    per-cycle LSolver loop that CG-routed fits keep); the statistics path has its own interruption test."""
    state,cache,problem=problem_of('capture',2)
    lam,ranks,kw=1e-3,[2,3],dict(rel_stop=1e-4,route='streamed')
    ref=GH.fit_rank(problem,lam,ranks,**kw)
    assert ref['converged'] and ref['trace'][-1].get('final_L')
    owner,name,nth,off=HOOKS[where]
    nth=len(ref['trace']) if nth=='last' else nth                    # one LSolver call per trace record
    count=dict(n=0,calls=0,at=None)
    counting=GH.HeadProblem(cache,state,problem.feats,chunk=5,check=lambda:count.__setitem__('n',count['n']+1))
    real=getattr(owner,name)
    def mark(*a,**k):
        count['calls']+=1
        if count['calls']==nth:count['at']=count['n']
        return real(*a,**k)
    monkeypatch.setattr(owner,name,mark)
    GH.fit_rank(counting,lam,ranks,**kw)
    monkeypatch.setattr(owner,name,real)
    assert count['at'] is not None and count['at']+off<=count['n']
    clock=Clock()
    s1=session(tmp_path,clock,limit=count['at']+off)
    p1=GH.HeadProblem(cache,state,problem.feats,chunk=5,check=ticking(s1,clock).check)
    with pytest.raises(R.BudgetInterrupted) as hit:
        with s1.unit('fit',kind='head_fit'),s1.unit('nested',kind='inner'):
            GH.fit_rank(p1,lam,ranks,stats_dir=tmp_path/'stats',state=tmp_path/'fit_state',**kw)
    s1.close('budget_interrupted')
    first=json.loads((tmp_path/'resources.json').read_text())
    assert first['seconds']==clock.t==count['at']+off and hit.value.checkpoint
    saved=torch.load(next(tmp_path.glob('fit_state.*.pt')),weights_only=True)
    assert not saved['converged'] and saved['phase']==('L' if where=='final_refresh' else 'initialized')
    if where=='final_refresh':
        assert len(saved['trace'])==len(ref['trace'])-2 and saved['cycle']==ref['cycles']-1
    partial=list((tmp_path/'stats').glob('*/partial.pt'))
    assert bool(partial)==(where=='statistics')
    s2=session(tmp_path,clock,limit=1e9)
    p2=GH.HeadProblem(cache,state,problem.feats,chunk=5,check=ticking(s2,clock).check)
    fit=GH.fit_rank(p2,lam,ranks,stats_dir=tmp_path/'stats',state=tmp_path/'fit_state',**kw)
    s2.close()
    second=json.loads((tmp_path/'resources.json').read_text())
    assert second['seconds']==clock.t and second['seconds']>first['seconds']
    assert [s['status'] for s in second['sessions']]==['budget_interrupted','closed']
    assert sum(s['seconds'] for s in second['sessions'])==second['seconds']
    assert fit['converged'] and fit['reason']==ref['reason'] and len(fit['trace'])==len(ref['trace'])
    assert [(t['cycle'],bool(t.get('final_L'))) for t in fit['trace']]==[(t['cycle'],bool(t.get('final_L'))) for t in ref['trace']]
    assert fit['seconds_total']>0 and all(t['cg']['converged'] for t in fit['trace'])
    for a,c in zip(fit['L']+fit['D'],ref['L']+ref['D']):
        torch.testing.assert_close(a,c,rtol=1e-12,atol=1e-13)
    assert all(t['cg']['streamed_residual']<=1e-10 for t in fit['trace'])
    assert fit['statistics']['resumed_from']==(5 if where=='statistics' else 0) or fit['statistics']['reused']
    if where=='statistics':
        fresh=GH.reduced_stats(problem)
        st=torch.load(next((tmp_path/'stats').glob('*/stats.pt')),weights_only=True)
        assert all(torch.equal(st[k],fresh[k].cpu()) for k in ('G0','Gc','C'))
    again=GH.fit_rank(GH.HeadProblem(cache,state,problem.feats,chunk=5),lam,ranks,stats_dir=tmp_path/'stats',
                      state=tmp_path/'fit_state',**kw)
    assert again['converged'] and again['trace']==fit['trace']   # a finished state is re-verified, not refitted


def test_session_is_shared_cumulative_and_never_reset(tmp_path):
    """Nested users of one record share one accrual stream; a restart keeps the cumulative seconds; the limit counts
    every session; a stop request interrupts at the next check."""
    clock=Clock()
    a=R.open_session(tmp_path/'resources.json',tmp_path,limit_seconds=10.,clock=clock,heartbeat_s=None,reserve_bytes=0)
    b=R.open_session(tmp_path/'resources.json',tmp_path,limit_seconds=10.,clock=clock,heartbeat_s=None,reserve_bytes=0)
    assert a is b
    with a.unit('outer'),a.unit('inner'):clock.t+=3.
    b.close();assert not a.closed
    a.close()
    assert json.loads((tmp_path/'resources.json').read_text())['seconds']==3.
    c=R.open_session(tmp_path/'resources.json',tmp_path,limit_seconds=10.,clock=clock,heartbeat_s=None,reserve_bytes=0)
    clock.t+=6.;c.check()
    clock.t+=1.
    with pytest.raises(R.BudgetInterrupted) as hit:c.check()
    assert hit.value.reason=='time' and isinstance(hit.value,R.Boundary)
    c.close()
    rec=json.loads((tmp_path/'resources.json').read_text())
    assert rec['seconds']==10. and len(rec['sessions'])==2
    d=R.open_session(tmp_path/'resources.json',tmp_path,limit_seconds=20.,clock=clock,heartbeat_s=None,reserve_bytes=0)
    d.request_stop()
    with pytest.raises(R.BudgetInterrupted) as hit:d.check()
    assert hit.value.reason=='stop'
    d.close()


# ============================================================================================================ statistics path
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('Q',[0,2])
@pytest.mark.parametrize('level',['view','capture'])
def test_d_stats_from_statistics_equal_the_streamed_pass(device,Q,level):
    """Round 3: the D-step statistics regrouped from the reduced statistics (Hs = C^T Lf, GG = Lf^T G_0 Lf, GGc_c = Lf^T
    G_c Lf, d1, penalty) equal the streamed d_stats pass within 1e-12 relative on the known-answer fixture (mixed
    footprints, a missing coordinate, unequal views, two overlapping heads), at the solved L and at a random L; the D step
    from either gives the same update."""
    state,cache,problem=problem_of(level,Q,device)
    rp=GH.RankProblem(problem,directions(state.H+state.Q,(2,3),device))
    st=GH.reduced_stats(problem)
    g=torch.Generator().manual_seed(3)
    solved=GH.LSolver(problem,1e-3)(rp)[0]
    rand=[torch.randn(m,r,generator=g,dtype=F64).to(device) for m,r in zip(problem.feats.sizes,rp.ranks)]
    for Ls in (solved,rand):
        a,b=rp.d_stats(Ls),rp.d_stats_reduced(st,Ls)
        for k in ('Hs','GG','GGc'):
            if Q==0 and k=='GGc':
                assert a[k] is None and b[k] is None
                continue
            assert a[k].shape==b[k].shape and float((a[k]-b[k]).norm())<=1e-12*float(a[k].norm()),(k,float((a[k]-b[k]).norm()/a[k].norm()))
        assert abs(a['d1']-b['d1'])<=1e-12*abs(a['d1']) and a['pen']==b['pen']
        ea,eb=rp.d_value(a,rp.Dc,1e-3),rp.d_value(b,rp.Dc,1e-3)
        assert abs(ea-eb)<=1e-12*abs(ea)
        torch.testing.assert_close(rp.d_gradient(a,rp.Dc),rp.d_gradient(b,rp.Dc),rtol=1e-11,atol=1e-14)
    r1,r2=GH.RankProblem(problem,rp.D),GH.RankProblem(problem,rp.D)
    s1,s2=r1.step_D(solved,1e-3),r2.step_D(solved,1e-3,stats=st)
    assert s1[0]==s2[0]>0 and abs(s1[2]-s2[2])<=1e-12*abs(s1[2]) and abs(s1[1]-s2[1])<=1e-12*abs(s1[1])
    torch.testing.assert_close(r1.Dc,r2.Dc,rtol=1e-10,atol=1e-12)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('Q',[0,2])
def test_statistics_path_reproduces_the_streamed_trajectory(device,Q,monkeypatch):
    """Round 3: with the cap forced equal, the cycles run from the reduced statistics reproduce the streamed fit_rank
    trajectory (E_after_L and E_after_D of every cycle within 1e-10 relative), stop at the same cycle under the same rule
    (relative objective convergence after at least 5 cycles; the cycle cap when it binds first) and end with a final L that
    passes the streamed verification (fresh residual, objective gap, not above cycle 0). Only cycle 0 and the final
    refresh call LSolver; the alternation makes no pass over the rows."""
    state,cache,problem=problem_of('capture',Q,device)
    lam,ranks=1e-2,[2,3]
    calls,real=[],GH.LSolver.__call__
    monkeypatch.setattr(GH.LSolver,'__call__',lambda self,rp,x0=None:calls.append(problem.passes) or real(self,rp,x0))
    for cap,reason in ((200,'relative objective convergence'),(6,'cycle budget exhausted')):
        ref=GH.fit_rank(problem,lam,ranks,cycles=cap,route='streamed')
        n0=len(calls)
        new=GH.fit_rank(problem,lam,ranks,stats_cycles=cap)
        assert ref['route']=='streamed' and new['route']=='statistics' and new['cap']==cap
        assert ref['reason']==new['reason']==reason and ref['cycles']==new['cycles']>=5
        rows_r=[t for t in ref['trace'] if not t.get('final_L')]
        rows_n=[t for t in new['trace'] if not t.get('final_L')]
        assert [t['cycle'] for t in rows_r]==[t['cycle'] for t in rows_n]==list(range(new['cycles']))
        for a,c in zip(rows_r,rows_n):
            for k in ('E_after_L','E_after_D'):
                assert abs(a[k]-c[k])<=1e-10*abs(a[k]),(a['cycle'],k,a[k],c[k])
            assert a['d_accepted']==c['d_accepted']
        assert rows_n[0]['cg']['converged'] and rows_n[0]['cg']['streamed_residual']<=1e-10
        assert all('cg' not in t and t['dense_residual']<=1e-10 for t in rows_n[1:])
        assert new['alternation']['cycles']==new['cycles']-1 and new['seconds']>0
        if cap==200:
            assert len(calls)-n0==2 and calls[n0+1]==calls[n0]+new['trace'][0]['passes']   # no pass between the two
            ver=new['verification']
            assert new['converged'] and ver['passed'] and ver['streamed_residual']<=1e-10 and ver['objective_gap']<=1e-9
            assert ver['objective_streamed']<=ver['objective_cycle0']<=ver['objective_start']
            fin=GH.RankProblem(problem,new['D'])
            assert GH.verify_L(fin,new['L'],lam)<=1e-10
            assert abs(fin.value(new['L'],lam)['E']-ref['value']['E'])<=1e-10*abs(ref['value']['E'])
            assert abs(new['value']['E']-ref['value']['E'])<=1e-10*abs(ref['value']['E'])
        else:
            assert len(calls)-n0==1 and not new['converged'] and new['verification'] is None


@pytest.mark.parametrize('error',['statistics','system'])
def test_statistics_path_final_verification_failure_is_numerically_incomplete(monkeypatch,error):
    """Round 3: an error the alternation cannot see is caught by the final streamed verification. 'statistics': C scaled by
    1 + 1e-5 (cycle 0 solves with the streamed rhs and converges, recording the rhs gap; the final L meets its fresh
    streamed residual, but its statistics objective misses the streamed one by more than 1e-9). 'system': the data part
    of every reduced system after cycle 0's scaled by 4 (the alternation's dense residuals stay tiny; the final refresh
    cannot meet the fresh streamed residual). Either way: numerically incomplete, never converged, with diagnostics."""
    state,cache,problem=problem_of('capture',2)
    lam,ranks=1e-2,[2,3]
    if error=='statistics':
        real=GH.reduced_stats
        monkeypatch.setattr(GH,'reduced_stats',lambda *a,**k:(lambda st:dict(st,C=st['C']*(1.+1e-5)))(real(*a,**k)))
    else:
        real,count=GH.reduced_system,dict(n=0)
        def broken(st,rp,lam):
            A,b=real(st,rp,lam)
            count['n']+=1
            if count['n']==1:
                return A,b
            eye=lam*torch.eye(A.shape[0],dtype=F64)
            return (A-eye)*4.+eye,b
        monkeypatch.setattr(GH,'reduced_system',broken)
    fit=GH.fit_rank(problem,lam,ranks)
    assert fit['route']=='statistics' and not fit['converged']
    assert fit['reason'].startswith('final streamed verification failed')
    t0,ver=fit['trace'][0],fit['verification']
    assert t0['cg']['converged'] and t0['cg']['streamed_residual']<=1e-10 and not ver['passed']
    if error=='statistics':
        assert t0['cg']['rhs_statistics_gap']>1e-7 and t0['objective_statistics_gap']>1e-9
        assert ver['checks']['streamed_residual'] and not ver['checks']['objective_gap'] and ver['objective_gap']>1e-9
        assert ver['failed']=='objective_gap' and ver['streamed_residual']<=1e-10
    else:
        assert not ver['checks']['streamed_residual'] and ver['streamed_residual']>1e-10
        assert fit['trace'][-1]['final_L'] and not fit['trace'][-1]['cg']['converged']


SHOOKS=dict(statistics=(GH,'reduced_stats',1,2,'initialized'),verification=(GH.RankProblem,'operator',1,2,'initialized'),
            alternation=(GH.RankProblem,'step_D',3,1,'stats'),final_refresh=(GH.LSolver,'__call__',2,3,'refresh'))


@pytest.mark.parametrize('where',list(SHOOKS))
def test_statistics_path_interruption_resumes_the_uninterrupted_trajectory(tmp_path,monkeypatch,where):
    """Round 3: a budget boundary inside the statistics pass, inside cycle 0's streamed verification, at the per-cycle
    check in the middle of the alternation (cycle 3) or inside the final refresh propagates resumably, with the fit state
    of that phase written at the interruption (never converged); the resumed fit reproduces the uninterrupted one exactly
    (every trace row, cycles, rule, L and D) and the accounting sums both sessions; a finished state is re-verified."""
    state,cache,problem=problem_of('capture',2)
    lam,ranks=1e-2,[2,3]
    ref=GH.fit_rank(problem,lam,ranks)
    assert ref['route']=='statistics' and ref['converged'] and ref['cycles']>=6 and ref['trace'][-1].get('final_L')
    owner,name,nth,off,phase=SHOOKS[where]
    count=dict(n=0,calls=0,at=None)
    counting=GH.HeadProblem(cache,state,problem.feats,chunk=5,check=lambda:count.__setitem__('n',count['n']+1))
    real=getattr(owner,name)
    def mark(*a,**k):
        count['calls']+=1
        if count['calls']==nth:count['at']=count['n']
        return real(*a,**k)
    monkeypatch.setattr(owner,name,mark)
    GH.fit_rank(counting,lam,ranks)
    monkeypatch.setattr(owner,name,real)
    assert count['at'] is not None and count['at']+off<=count['n']
    clock=Clock()
    s1=session(tmp_path,clock,limit=count['at']+off)
    p1=GH.HeadProblem(cache,state,problem.feats,chunk=5,check=ticking(s1,clock).check)
    with pytest.raises(R.BudgetInterrupted) as hit:
        with s1.unit('fit',kind='head_fit'):
            GH.fit_rank(p1,lam,ranks,stats_dir=tmp_path/'stats',state=tmp_path/'fit_state')
    s1.close('budget_interrupted')
    first=json.loads((tmp_path/'resources.json').read_text())
    assert first['seconds']==clock.t==count['at']+off and hit.value.checkpoint
    saved=torch.load(next(tmp_path.glob('fit_state.*.pt')),weights_only=True)
    assert saved['phase']==phase and not saved['converged'] and saved['identity']['settings']['route']=='statistics'
    if where=='alternation':
        assert saved['cycle']==3 and [t['cycle'] for t in saved['trace']]==[0,1,2]
    if where=='final_refresh':
        assert saved['cycle']==ref['cycles'] and len(saved['trace'])==ref['cycles']
    assert bool(list((tmp_path/'stats').glob('*/partial.pt')))==(where=='statistics')
    s2=session(tmp_path,clock,limit=1e9)
    p2=GH.HeadProblem(cache,state,problem.feats,chunk=5,check=ticking(s2,clock).check)
    fit=GH.fit_rank(p2,lam,ranks,stats_dir=tmp_path/'stats',state=tmp_path/'fit_state')
    s2.close()
    second=json.loads((tmp_path/'resources.json').read_text())
    assert second['seconds']==clock.t>first['seconds'] and sum(s['seconds'] for s in second['sessions'])==second['seconds']
    assert fit['converged'] and fit['reason']==ref['reason'] and fit['cycles']==ref['cycles'] and fit['verification']['passed']
    key=lambda t:(t['cycle'],bool(t.get('final_L')),t['E_after_L'],t.get('E_after_D'),t.get('d_accepted'),t.get('dense_residual'))
    assert [key(t) for t in fit['trace']]==[key(t) for t in ref['trace']]
    for a,c in zip(fit['L']+fit['D'],ref['L']+ref['D']):
        torch.testing.assert_close(a,c,rtol=0.,atol=0.)
    assert fit['seconds_total']>0 and fit['alternation']['cycles']==ref['alternation']['cycles']
    solves,rs=[],GH.LSolver.__call__
    monkeypatch.setattr(GH.LSolver,'__call__',lambda self,*a,**k:solves.append(1) or rs(self,*a,**k))
    again=GH.fit_rank(GH.HeadProblem(cache,state,problem.feats,chunk=5),lam,ranks,stats_dir=tmp_path/'stats',
                      state=tmp_path/'fit_state')
    assert again['converged'] and again['trace']==fit['trace'] and not solves   # re-verified, not refitted


def test_statistics_path_writes_its_state_periodically_and_at_phase_changes(tmp_path,monkeypatch):
    """Round 3: the fit state is written at its phase changes (initialized, the first alternation cycle, refresh, final) and
    at least every FIT_CHECKPOINT_S during the alternation (every cycle when that interval is 0)."""
    state,cache,problem=problem_of('capture',2)
    writes,real=[],GH.FitCheckpoint.write
    def rec(self):
        writes.append((self.last['phase'],self.last['cycle']))
        return real(self)
    monkeypatch.setattr(GH.FitCheckpoint,'write',rec)
    fit=GH.fit_rank(problem,1e-2,[2,3],state=tmp_path/'a')
    n=fit['cycles']
    assert writes==[('initialized',0),('stats',1),('refresh',n),('final',n)]
    writes.clear()
    monkeypatch.setattr(GH,'FIT_CHECKPOINT_S',0.)
    GH.fit_rank(problem,1e-2,[2,3],state=tmp_path/'b')
    assert [w for w in writes if w[0]=='stats']==[('stats',c) for c in range(1,n)]


def test_statistics_path_trace_is_bounded(monkeypatch):
    """Round 3: the statistics-path trace keeps all of the first 200 cycles, then every 100th and the last 200 (compact
    rows), plus the full records of cycle 0 and the final refresh; the same policy, scaled down, in a fit."""
    rows=[]
    for c in range(1000):
        GH._trace_add(rows,dict(cycle=c))
    assert [r['cycle'] for r in rows]==list(range(200))+list(range(200,800,100))+list(range(800,1000))
    rows=[]
    for c in range(350):
        GH._trace_add(rows,dict(cycle=c))
    assert [r['cycle'] for r in rows]==list(range(350))
    monkeypatch.setattr(GH,'TRACE_HEAD',5);monkeypatch.setattr(GH,'TRACE_EVERY',4);monkeypatch.setattr(GH,'TRACE_TAIL',3)
    state,cache,problem=problem_of('capture',2)
    fit=GH.fit_rank(problem,1e-3,[2,3])
    n=fit['cycles']
    assert fit['converged'] and n>20 and fit['trace'][-1]['final_L'] and 'cg' in fit['trace'][0]
    assert [t['cycle'] for t in fit['trace'][:-1]]==[c for c in range(n) if c<5 or c%4==0 or c>=n-3]
    assert fit['alternation']['trace_rows']==len(fit['trace']) and fit['alternation']['trace_policy']==GH.TRACE_POLICY


def test_cg_route_keeps_the_streamed_cycles(monkeypatch):
    """Round 3: a fit whose L solves route to CG keeps the streamed loop unchanged (every cycle and the final refresh call
    LSolver; D steps take streamed statistics); the statistics path refuses it."""
    state,cache,problem=problem_of('capture',2)
    monkeypatch.setattr(GH,'DENSE_BYTES',0)
    calls,real=[],GH.LSolver.__call__
    monkeypatch.setattr(GH.LSolver,'__call__',lambda self,rp,x0=None:calls.append(1) or real(self,rp,x0))
    steps,realD=[],GH.RankProblem.step_D
    monkeypatch.setattr(GH.RankProblem,'step_D',lambda self,*a,**k:steps.append(k.get('stats')) or realD(self,*a,**k))
    fit=GH.fit_rank(problem,.02,[2,2],cycles=4,maxiter=4000,rel_stop=1e-4)
    assert fit['route']=='streamed' and fit['cap']==4 and len(calls)==len(fit['trace']) and fit['statistics'] is None
    assert all(t['cg']['route']=='cg' and t['cg']['converged'] for t in fit['trace'])
    assert steps and all(s is None for s in steps)
    with pytest.raises(ValueError,match='statistics path'):
        GH.fit_rank(problem,.02,[2,2],route='statistics')


# ============================================================================================================ head fits
class FakeBudget:
    """The session interface; armed, it raises a budget interruption at a chosen later check. It records the reserve of
    every check and every unit."""
    def __init__(self):self.n=0;self.at=None;self.record=dict(seconds=0.);self.reserves=[];self.units=[]
    def check(self,reserve=None,need_seconds=0.):
        self.n+=1;self.reserves.append(reserve)
        if self.at is not None and self.n>=self.at:raise R.BudgetInterrupted('time','test')
    @contextlib.contextmanager
    def unit(self,label,reserve=0.,**kw):
        self.units.append(dict(kw,label=label,reserve=reserve))
        yield dict(label=label,status=None)
    def close(self,status='closed'):pass


def test_reused_head_fit_is_verified_freshly(lab,monkeypatch):
    """Round 2 (repair "Accuracy" 2 for cached solutions): a recorded converged head fit is reused only after a fresh
    streamed-residual check of its L at its D (one rhs and one operator evaluation, no refit). When the training rows
    change under an unchanged recorded identity the check misses and the fit is recomputed from the recorded (D, L) as a
    warm start, converged on the current rows, and the result says so."""
    state,cache,other,feats=lab_fit_setup(lab)
    d=lab.tmp/'fit'
    hs,r1,l1=G.head_fit(lab.store,state,cache,other,[feats],[4],.01,d)
    assert r1['solver_converged'] and r1.get('recomputed_from_record') is None
    calls=dict(rhs=0,op=0,fit=0)
    rr,ro,rf=GH.RankProblem.rhs,GH.RankProblem.operator,GH.fit_rank
    monkeypatch.setattr(GH.RankProblem,'rhs',lambda self:calls.__setitem__('rhs',calls['rhs']+1) or rr(self))
    monkeypatch.setattr(GH.RankProblem,'operator',lambda self,L,lam:calls.__setitem__('op',calls['op']+1) or ro(self,L,lam))
    monkeypatch.setattr(GH,'fit_rank',lambda *a,**k:calls.__setitem__('fit',calls['fit']+1) or rf(*a,**k))
    hs2,r2,l2=G.head_fit(lab.store,state,cache,other,[feats],[4],.01,d)
    assert r2['reused'] and calls==dict(rhs=1,op=1,fit=0) and r2['reuse_check']['fresh_residual']<=1e-10
    changed=GH.HeadCache(cache.level,dict(cache.a,h=np.asarray(cache.a['h'])*1.01),cache.meta)   # same recorded identity
    hs3,r3,l3=G.head_fit(lab.store,state,changed,other,[feats],[4],.01,d)
    assert not r3.get('reused') and calls['fit']==1 and r3['solver_converged']
    assert r3['recomputed_from_record']['fresh_residual']>1e-10 and r3['identity']==r1['identity']
    assert G.verify_fit(changed,state,[feats],hs3,.01)<=1e-10<G.verify_fit(changed,state,[feats],hs,.01)
    hs4,r4,l4=G.head_fit(lab.store,state,changed,other,[feats],[4],.01,d)
    assert r4['reused'] and calls['fit']==1 and r4['reuse_check']['fresh_residual']<=1e-10


def test_evaluation_interruption_carries_the_final_fit_state(lab,monkeypatch):
    """Round 2: a budget interruption in head_fit's selection evaluation, after fit_rank finished, carries the final
    fit-state checkpoint (not None) and writes no result; the rerun verifies that state without solving again."""
    state,cache,other,feats=lab_fit_setup(lab)
    budget=FakeBudget()
    real=GH.fit_rank
    def armed(*a,**k):
        out=real(*a,**k)
        budget.at=budget.n+1                                         # the evaluation's first row block
        return out
    monkeypatch.setattr(GH,'fit_rank',armed)
    with pytest.raises(R.BudgetInterrupted) as hit:
        G.head_fit(lab.store,state,cache,other,[feats],[4],.02,lab.tmp/'fit',budget=budget)
    assert hit.value.checkpoint and Path(hit.value.checkpoint).parent==lab.tmp/'fit'
    saved=torch.load(hit.value.checkpoint,weights_only=True)
    assert saved['phase']=='final' and saved['converged'] and not (lab.tmp/'fit'/'result.json').exists()
    monkeypatch.setattr(GH,'fit_rank',real)
    solves,rs=[],GH.LSolver.__call__
    monkeypatch.setattr(GH.LSolver,'__call__',lambda self,*a,**k:solves.append(1) or rs(self,*a,**k))
    hs,r,l=G.head_fit(lab.store,state,cache,other,[feats],[4],.02,lab.tmp/'fit',budget=FakeBudget())
    assert r['solver_converged'] and not solves and not r.get('reused')


def test_head_fit_checks_use_the_full_limit_and_new_fits_start_until_it(lab):
    """Checks inside a running head fit use the full limit, even under a unit that sets a reserve, so crossing 75 % of the
    limit mid-fit is no interruption. Since 2026-10-05 the pre-check that starts a new fit has no reserve either
    (NEW_FIT_RESERVE = 0: fits are checkpointed and resume exactly): it refuses only at the full limit, before any work."""
    assert G.NEW_FIT_RESERVE==0.
    state,cache,other,feats=lab_fit_setup(lab)
    counting=FakeBudget()
    G.head_fit(lab.store,state,cache,other,[feats],[4],.03,lab.tmp/'count',budget=counting)
    T=float(counting.n)
    clock=Clock();s=session(lab.tmp/'budget',clock,limit=4.*T)
    clock.t=2.8*T                                                     # 70 % used: the pre-check passes
    with s.unit('fit',reserve=G.NEW_FIT_RESERVE,kind='head_fit'):
        hs,r,l=G.head_fit(lab.store,state,cache,other,[feats],[4],.03,lab.tmp/'fit',budget=ticking(s,clock),
                          reserve=G.NEW_FIT_RESERVE)
    assert r['solver_converged'] and 3.*T<clock.t<4.*T               # it crossed 75 % and finished
    clock.t=4.*T                                                      # the full limit: a new fit is refused before any work
    with pytest.raises(R.BudgetInterrupted) as hit:
        G.head_fit(lab.store,state,cache,other,[feats],[4],.05,lab.tmp/'fit2',budget=ticking(s,clock),
                   reserve=G.NEW_FIT_RESERVE)
    assert not hit.value.started and not (lab.tmp/'fit2').exists()
    s.close()


# ============================================================================================================ screen
class FakeCompare:
    def __init__(self,store,selection):self.verified=np.ones(selection.N,bool)
    def compare(self,*a,**k):return dict(advance=False,supported=False,provisional_positive=False)


class FitAlias:
    """The lab provider with the dev stream serving as the screen's fit stream."""
    def __init__(self,prov):self.prov=prov
    def source(self,stream,role='fit'):return self.prov.source('dev' if stream=='fit' else stream,role)
    def __getattr__(self,name):return getattr(self.prov,name)


def test_screen_ledger_keeps_unfinished_and_resumes(lab,monkeypatch):
    """A boundary inside the third initial fit: that row is budget_interrupted with its checkpoint, the untouched grid
    stays unsearched, no head is selected and the stop propagates. A rerun refused at the pre-check of that fit keeps its
    row and checkpoint (round 2). The next rerun reuses finished fits (freshly verified), resumes the interrupted one and
    keeps every row of the registered grid. Head-fit units add no reserve: checks inside a fit use the full limit and
    the pre-checks of new work for a fit pass NEW_FIT_RESERVE (0 since 2026-10-05)."""
    cfg=F.TrialConfig(stream='dev',H=4).canonical()
    F.run_trial(lab.store,cfg,provider=lab.prov,controls=())
    state,_=F.load_state(lab.store,cfg)
    monkeypatch.setattr(lab.store,'verify',lambda *a,**k:None)
    monkeypatch.setattr(G,'Comparisons',FakeCompare)
    monkeypatch.setattr(G.L,'lambda_f_grid',lambda n:[.01,.1])
    end=lab.store.out/'dependence'/'endpoints.json';end.parent.mkdir(parents=True,exist_ok=True)
    end.write_text(json.dumps(dict(result=dict(lower_percentile_m=9000.,upper_percentile_m=15000.))))
    real,calls=G.head_fit,dict(n=0)
    def arming(budget,stop_on,delay=4):
        def hf(*a,**k):
            calls['n']+=1
            if calls['n']==stop_on:budget.at=budget.n+delay
            return real(*a,**k)
        return hf
    budget=FakeBudget();monkeypatch.setattr(G,'head_fit',arming(budget,3))
    directory=lab.tmp/'geographic_production'/'head_screen'
    with pytest.raises(R.BudgetInterrupted):G.screen(lab.store,state,cfg,FitAlias(lab.prov),directory,budget=budget)
    screen=json.loads((directory/'screen.json').read_text())
    rows=json.loads((directory/'ledger.json').read_text())
    assert screen['status']=='budget_interrupted' and screen['resumable'] and screen['selected_head'] is None
    assert [r['status'] for r in rows]==['converged','converged','budget_interrupted','unsearched_resource']
    assert rows[2]['checkpoint'] and not (directory/'fits'/rows[2]['key']/'result.json').exists()
    assert {u['reserve'] for u in budget.units if u.get('kind')=='head_fit'}=={0.}
    assert set(budget.reserves)<={None,0.,G.NEW_FIT_RESERVE} and G.NEW_FIT_RESERVE in budget.reserves
    assert G.NEW_FIT_RESERVE==0. and budget.reserves.count(0.)>0
    before=dict(rows[2])
    calls['n']=0;budget=FakeBudget();monkeypatch.setattr(G,'head_fit',arming(budget,3,delay=1))   # refused at its pre-check
    with pytest.raises(R.BudgetInterrupted):G.screen(lab.store,state,cfg,FitAlias(lab.prov),directory,budget=budget)
    rows=json.loads((directory/'ledger.json').read_text())
    assert [r['status'] for r in rows]==['converged','converged','budget_interrupted','unsearched_resource']
    assert rows[2]['checkpoint']==before['checkpoint'] and rows[2]['attempts']==1 and 'last_refusal' in rows[2]
    assert [r.get('reused') for r in rows[:2]]==[True,True]
    assert json.loads((directory/'screen.json').read_text())['interrupted'][0]['checkpoint']==before['checkpoint']
    calls['n']=0;budget=FakeBudget();monkeypatch.setattr(G,'head_fit',arming(budget,5))
    with pytest.raises(R.BudgetInterrupted):G.screen(lab.store,state,cfg,FitAlias(lab.prov),directory,budget=budget)
    rows=json.loads((directory/'ledger.json').read_text())
    assert [r['status'] for r in rows[:4]]==['converged']*4 and [r.get('reused') for r in rows[:4]]==[True,True,False,False]
    assert rows[2]['attempts']==2 and rows[4]['tag']=='length_addition' and rows[4]['status']=='budget_interrupted'


# ============================================================================================================ start reuse
def start_setup(Q,device='cpu',lengths=(1000.,3000.)):
    """The known-answer fixture (problem_of: mixed footprints, a missing coordinate, unequal views, two overlapping local
    heads) as head_fit inputs: training and selection caches with recorded identities and the heads. Output ranks below
    H + Q, so fit_rank's own start calls init_D for every head."""
    state,cache,problem=problem_of('capture',Q,device,lengths=lengths)
    train=GH.HeadCache(cache.level,cache.a,dict(cache.meta,identity=dict(name='start-reuse training')))
    sel=GH.HeadCache(cache.level,cache.a,dict(cache.meta,identity=dict(name='start-reuse selection')))
    return state,train,sel,list(problem.feats.heads)


def counted_init(monkeypatch):
    """Record the head index of every init_D call (functools.wraps keeps init_D's signature, read by start_identity)."""
    calls,real=[],GH.init_D
    @functools.wraps(real)
    def counted(*a,**k):
        calls.append(a[1])
        return real(*a,**k)
    monkeypatch.setattr(GH,'init_D',counted)
    return calls


def own_start(mp):
    """head_fit as before the start reuse: starting_directions hands fit_rank D0 = None (fit_rank's own start)."""
    mp.setattr(G,'starting_directions',lambda *a,**k:(None,dict(route='fit_rank',cached=False,reason='own start (test)')))


def same_fit(a,b,exact):
    """Two head_fit outputs (heads, result, losses) follow the same trajectory: every trace row (cycle, final refresh,
    accepted D iterations, E_after_L, E_after_D; dense residuals and streamed verifications), cycles, rule, verification,
    final L and D and selection losses, bitwise when `exact`, else E within 1e-14 relative and L, D, losses within 1e-13."""
    (ha,ra,la),(hb,rb,lb)=a,b
    assert (ra['cycles'],ra['solver_reason'],ra['solver_converged'],ra['route'])==(rb['cycles'],rb['solver_reason'],
                                                                                 rb['solver_converged'],rb['route'])
    row=lambda t:(t['cycle'],bool(t.get('final_L')),t.get('d_accepted'))
    assert [row(t) for t in ra['trace']]==[row(t) for t in rb['trace']]
    for s,t in zip(ra['trace'],rb['trace']):
        for k in ('E_after_L','E_after_D'):
            assert (s.get(k) is None)==(t.get(k) is None)
            if s.get(k) is not None:
                assert s[k]==t[k] if exact else abs(s[k]-t[k])<=1e-14*abs(s[k]),(s['cycle'],k,s[k],t[k])
        if exact:
            assert s.get('dense_residual')==t.get('dense_residual')
            assert (s.get('cg') or {}).get('streamed_residual')==(t.get('cg') or {}).get('streamed_residual')
    va,vb=ra['verification'],rb['verification']
    assert (va is None)==(vb is None) and (va is None or va['passed']==vb['passed'])
    if va is not None and exact:
        assert {k:va[k] for k in ('streamed_residual','objective_streamed','objective_statistics','objective_gap')}== \
               {k:vb[k] for k in ('streamed_residual','objective_streamed','objective_statistics','objective_gap')}
    for x,y in zip(ha.L+ha.D,hb.L+hb.D):
        if exact:
            assert torch.equal(x,y)
        else:
            torch.testing.assert_close(x,y,rtol=1e-13,atol=1e-13*float(x.abs().max()))
    if exact:
        np.testing.assert_array_equal(np.asarray(la),np.asarray(lb))
        assert ra['G_all_known']==rb['G_all_known']
    else:
        np.testing.assert_allclose(np.asarray(la),np.asarray(lb),rtol=1e-13,atol=1e-13*float(np.abs(la).max()))


def same_init(a,b,exact):
    """init records (one per head): identical, or on CUDA equal up to 1e-12 relative in the singular values and residual."""
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if exact:
            assert x==y
            continue
        num=('singular_values','residual')
        assert {k:v for k,v in x.items() if k not in num}=={k:v for k,v in y.items() if k not in num}
        np.testing.assert_allclose(x['singular_values'],y['singular_values'],rtol=1e-12,atol=1e-300)
        assert abs(x['residual']-y['residual'])<=1e-12*abs(x['residual'])+1e-300


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('Q',[0,2])
def test_start_reuse_reproduces_fit_ranks_own_start(tmp_path,monkeypatch,device,Q):
    """Init reuse (2026-10-05): head_fit with the stored starting directions equals head_fit with fit_rank's own start, ridge
    by ridge, on the known-answer fixture: every cycle's E_after_L and E_after_D, cycles, rule, verification, final L and D
    and losses (bitwise on the CPU; on CUDA, whose init_D may differ in the last bits between runs, 1e-14 relative in E and
    1e-13 in L and D). The start is computed twice per head (start guard: the two computations agree and the first is
    stored with that confirmation) and the second ridge reads the stored directions, which keep init_D's values and layout;
    the fit identity and the recorded init are those of fit_rank's own start; result.json carries init_source (route,
    cached, key, file sha256, init_D's records, confirmation). A fit completed from fit_rank's own start is reused by the
    new code (fresh residual check only: no init_D, no fit_rank)."""
    state,train,sel,heads=start_setup(Q,device)
    ranks,lams,exact=[2,3],(1e-2,1e-3),device=='cpu'
    probe=GH.HeadProblem(train,state,heads,chunk=2048)              # init_D's own output layout (QR's Q), per head
    layout=[(tuple(d.shape),d.stride(),d.device) for d in (GH.init_D(probe,b,r)[0] for b,r in enumerate(ranks))]
    calls=counted_init(monkeypatch)
    own={}
    with monkeypatch.context() as mp:
        own_start(mp)
        for lam in lams:
            own[lam]=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'own'/str(lam))
    assert calls==[0,1]*len(lams)                                   # fit_rank's own start: every head, every ridge
    calls.clear()
    seen,rf=[],GH.fit_rank
    monkeypatch.setattr(GH,'fit_rank',lambda *a,**k:seen.append([(tuple(d.shape),d.stride(),d.device) for d in k['D0']])
                        or rf(*a,**k))
    new={lam:G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'reuse'/str(lam)) for lam in lams}
    assert calls==[0,1,0,1]                                         # two agreeing computations serve both ridges
    assert seen==[layout,layout]                                    # computed, then read back in init_D's layout
    for i,lam in enumerate(lams):
        same_fit(own[lam],new[lam],exact)
        r0,r1=own[lam][1],new[lam][1]
        assert r1['identity']==r0['identity'] and r0['identity']['prior'] is None
        same_init(r1['init'],r0['init'],exact)
        assert all('singular_values' in x and x['purpose'].startswith('geo-output-rank-svd|head=') for x in r1['init'])
        src=json.loads((tmp_path/'reuse'/str(lam)/'result.json').read_text())['init_source']
        assert src['route']=='init_store' and src['cached']==(i>0) and src['refused'] is None
        conf=src['confirmation']
        assert conf['agree'] and conf['computations']==2 and conf['pair']==[0,1] and conf['tol']==G.START_AGREE_TOL
        assert len(conf['checks'])==1 and all(h['agree'] for h in conf['checks'][0]['heads'])
        assert all(h[k]<=G.START_AGREE_TOL and (h[k]==0. or not exact) for h in conf['checks'][0]['heads']
                   for k in ('gram','singular_values','residual_norm'))
        assert src['sha256']==hashlib.sha256(Path(src['path']).read_bytes()).hexdigest()
        assert Path(src['path']).parent.parent==tmp_path/'reuse'/'_statistics'/'init'
        same_init(src['info'],r0['init'],exact)
        assert json.loads((tmp_path/'own'/str(lam)/'result.json').read_text())['init_source']['route']=='fit_rank'
    keys={new[lam][1]['init_source']['key'] for lam in lams}
    assert len(keys)==1
    man=json.loads((tmp_path/'reuse'/'_statistics'/'init'/next(iter(keys))[:24]/'manifest.json').read_text())
    assert man['identity']['ranks']==ranks and man['identity']['init_D']==dict(oversample=8,power=1,probes=8)
    assert man['status']=='confirmed' and man['confirmation']==new[lams[0]][1]['init_source']['confirmation']
    assert man['identity']['confirmation']==dict(tol=G.START_AGREE_TOL,computations=G.START_COMPUTATIONS)
    assert man['identity']['code']==GH._CODE_SHA and man['identity']['device']==torch.device(device).type
    calls.clear();seen.clear()
    again=G.head_fit(None,state,train,sel,heads,ranks,lams[0],tmp_path/'own'/str(lams[0]))
    assert again[1]['reused'] and again[1]['reuse_check']['fresh_residual']<=1e-10 and not calls and not seen


def test_start_reuse_serves_only_its_key_and_refuses_tampering(tmp_path,monkeypatch):
    """The stored starting directions serve exactly their key: another ridge reads them; other features, another training
    cache, other ranks, another purpose, another solver code or feature-row code compute their own (init_D twice, a new
    entry). A tampered directions file (sha256), a manifest with another key, a manifest without a confirmation by two
    agreeing computations and a consistent manifest over directions that are not orthonormal are refused (recorded in
    init_source) and recomputed to the identical directions."""
    state,train,sel,heads=start_setup(2)
    calls=counted_init(monkeypatch)
    root=tmp_path/'s'/'_statistics'/'init'
    entries=lambda:sorted(p.name for p in root.iterdir())
    def fit(name,lam=1e-2,ranks=(2,3),hs=None,tr=None,purpose='geo-output-rank-svd'):
        calls.clear()
        out=G.head_fit(None,state,tr or train,sel,hs or heads,list(ranks),lam,tmp_path/'s'/name,purpose=purpose)
        assert out[1]['solver_converged']
        return out[1]['init_source'],list(calls)
    twice=[0,1,0,1]                                                 # the start guard: two agreeing computations per head
    src,c=fit('base')
    assert not src['cached'] and c==twice and entries()==[src['key'][:24]]
    s,c=fit('ridge',lam=1e-3)
    assert s['cached'] and not c and (s['key'],s['sha256'],s['tensors_sha256'])==(src['key'],src['sha256'],src['tensors_sha256'])
    other_heads=problem_of('capture',2,lengths=(1000.,2000.))[2].feats.heads
    other_train=GH.HeadCache(train.level,train.a,dict(train.meta,identity=dict(name='another training cache')))
    keys={src['key']}
    variants=dict(features=dict(hs=list(other_heads)),training=dict(tr=other_train),ranks=dict(ranks=(2,2)),
                  purpose=dict(purpose='geo-output-rank-svd-second'))
    for name,kw in variants.items():
        s,c=fit(name,**kw)
        assert not s['cached'] and c==twice and s['key'] not in keys,name
        keys.add(s['key'])
    for name,attr,value in (('code','_CODE_SHA','0'*64),('row_code','ROW_CODE',dict(GH.ROW_CODE,geo='0'*64))):
        with monkeypatch.context() as mp:
            mp.setattr(GH,attr,value)
            s,c=fit(name)
        assert not s['cached'] and c==twice and s['key'] not in keys,name
        keys.add(s['key'])
    assert entries()==sorted(k[:24] for k in keys)
    f,m=root/src['key'][:24]/'directions.pt',root/src['key'][:24]/'manifest.json'
    z=torch.load(f,weights_only=True)
    good=[x.clone() for x in z['D']]
    assert z['strides']==[[1,6],[1,6]] and all(x.stride()==(1,6) for x in z['D'])   # init_D's layout, kept on disk
    z['D'][0][0,0]+=1e-3                                            # tampered values, manifest not updated
    torch.save(z,f)
    s,c=fit('tampered',lam=1e-4)
    assert not s['cached'] and s['refused']=='file sha256 differs from the manifest' and c==twice
    assert s['tensors_sha256']==src['tensors_sha256'] and all(torch.equal(a,b) for a,b in zip(torch.load(f,weights_only=True)['D'],good))
    rec=json.loads(m.read_text());m.write_text(json.dumps(dict(rec,key='0'*64)))
    s,c=fit('manifest',lam=1e-5)
    assert not s['cached'] and s['refused']=='manifest key differs' and c==twice
    for name,edit in (('unconfirmed',dict(confirmation=dict(rec['confirmation'],agree=False))),
                      ('single',dict(confirmation=dict(rec['confirmation'],computations=1))),('status',dict(status=None))):
        m.write_text(json.dumps(dict(json.loads(m.read_text()),**edit)))   # an entry that records no confirmation
        s,c=fit(name,lam=1e-5)
        assert not s['cached'] and s['refused']=='not confirmed by two agreeing computations' and c==twice,name
        assert s['tensors_sha256']==src['tensors_sha256'] and json.loads(m.read_text())['status']=='confirmed'
    z=torch.load(f,weights_only=True);z['D'][1]=2.*z['D'][1];torch.save(z,f)   # a consistent record of wrong directions
    rec=json.loads(m.read_text())
    m.write_text(json.dumps(dict(rec,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),tensors_sha256=GH.tensors_sha(*z['D']))))
    s,c=fit('scaled',lam=1e-6)
    assert not s['cached'] and s['refused']=='head 1: columns not orthonormal' and c==twice
    s,c=fit('after',lam=1e-7)
    assert s['cached'] and not c and s['tensors_sha256']==src['tensors_sha256']


def test_start_reuse_keeps_the_budget_behaviour(tmp_path,monkeypatch):
    """The start keeps the head fit's budget behaviour. A refused pre-check of a new fit computes nothing (no init_D, no
    directory, nothing stored). A boundary inside the init_D passes of the first or of the second computation of the start
    (start guard) propagates as started work, with nothing stored, no fit state and no result; the resume recomputes the
    start (twice) and equals the uninterrupted fit bitwise. A boundary after the directions are stored (inside the
    statistics pass) resumes with the stored directions (no init_D) and the fit state of that same start, again bitwise
    equal to the uninterrupted fit."""
    state,train,sel,heads=start_setup(2)
    lam,ranks=1e-2,[2,3]
    ref=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'ref'/'fit')
    marks=dict(init=[],stats=[])
    count=FakeBudget()                                              # counts every check of an uninterrupted fit
    real_init,real_stats=GH.init_D,GH.reduced_stats
    @functools.wraps(real_init)
    def init_marked(*a,**k):
        marks['init'].append(count.n)
        return real_init(*a,**k)
    def stats_marked(*a,**k):
        marks['stats'].append(count.n)
        return real_stats(*a,**k)
    with monkeypatch.context() as mp:
        mp.setattr(GH,'init_D',init_marked);mp.setattr(GH,'reduced_stats',stats_marked)
        G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'count'/'fit',budget=count)
    at_init,at_stats=marks['init'][0],marks['stats'][0]
    assert at_init==1 and at_stats>at_init+2                        # the pre-check, then init_D's passes, then the fit
    assert len(marks['init'])==4 and at_stats>marks['init'][3]>marks['init'][2]>marks['init'][1]>at_init   # two computations
    calls=counted_init(monkeypatch)
    init_root=lambda name:tmp_path/name/'_statistics'/'init'
    clock=Clock();s=session(tmp_path/'budget0',clock,limit=100.)
    clock.t=100.                                                    # the full limit: a new fit is refused at its pre-check
    with pytest.raises(R.BudgetInterrupted) as hit:
        G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'refused'/'fit',budget=ticking(s,clock),
                   reserve=G.NEW_FIT_RESERVE)
    s.close('budget_interrupted')
    assert not hit.value.started and not calls and not (tmp_path/'refused').exists()
    clock=Clock();s1=session(tmp_path/'budget1',clock,limit=at_init+2.)   # the second check inside init_D
    with pytest.raises(R.BudgetInterrupted) as hit:
        G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'a'/'fit',budget=ticking(s1,clock))
    s1.close('budget_interrupted')
    assert hit.value.started and calls==[0] and clock.t==at_init+2. and not init_root('a').exists()
    assert not list((tmp_path/'a'/'fit').glob('fit_state.*.pt')) and not (tmp_path/'a'/'fit'/'result.json').exists()
    calls.clear()
    s2=session(tmp_path/'budget1',clock,limit=1e9)
    out=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'a'/'fit',budget=ticking(s2,clock))
    s2.close()
    assert calls==[0,1,0,1] and not out[1]['init_source']['cached']   # recomputed: nothing had been stored
    same_fit(ref,out,True)
    same_init(out[1]['init'],ref[1]['init'],True)
    calls.clear()
    second=marks['init'][2]                                         # the second computation's first init_D call
    clock=Clock();s5=session(tmp_path/'budget3',clock,limit=second+2.)
    with pytest.raises(R.BudgetInterrupted) as hit:
        G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'c'/'fit',budget=ticking(s5,clock))
    s5.close('budget_interrupted')
    assert hit.value.started and calls==[0,1,0] and clock.t==second+2. and not init_root('c').exists()
    assert not list((tmp_path/'c'/'fit').glob('fit_state.*.pt')) and not (tmp_path/'c'/'fit'/'result.json').exists()
    calls.clear()
    s6=session(tmp_path/'budget3',clock,limit=1e9)
    out=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'c'/'fit',budget=ticking(s6,clock))
    s6.close()
    assert calls==[0,1,0,1] and not out[1]['init_source']['cached'] and out[1]['init_source']['confirmation']['agree']
    same_fit(ref,out,True)
    same_init(out[1]['init'],ref[1]['init'],True)
    calls.clear()
    clock=Clock();s3=session(tmp_path/'budget2',clock,limit=at_stats+1.)  # the first check inside the statistics pass
    with pytest.raises(R.BudgetInterrupted) as hit:
        G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'b'/'fit',budget=ticking(s3,clock))
    s3.close('budget_interrupted')
    assert hit.value.started and hit.value.checkpoint and calls==[0,1,0,1] and len(list(init_root('b').glob('*/manifest.json')))==1
    saved=torch.load(next((tmp_path/'b'/'fit').glob('fit_state.*.pt')),weights_only=True)
    assert saved['phase']=='initialized' and saved['identity']['D0'] is not None and saved['identity']['L0'] is None
    assert not (tmp_path/'b'/'fit'/'result.json').exists()
    calls.clear()
    s4=session(tmp_path/'budget2',clock,limit=1e9)
    out=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'b'/'fit',budget=ticking(s4,clock))
    s4.close()
    assert not calls and out[1]['init_source']['cached'] and len(list((tmp_path/'b'/'fit').glob('fit_state.*.pt')))==1
    rec=json.loads((tmp_path/'budget2'/'resources.json').read_text())
    assert rec['seconds']==clock.t and [x['status'] for x in rec['sessions']]==['budget_interrupted','closed']
    same_fit(ref,out,True)
    same_init(out[1]['init'],ref[1]['init'],True)


def test_start_reuse_resumes_a_fit_begun_from_fit_ranks_own_start(tmp_path,monkeypatch):
    """A fit interrupted before the start reuse existed (its fit state written from fit_rank's own start, D0 = None)
    resumes from that state through fit_rank's own start: no init_D, nothing stored, init_source names that route, and
    the result equals the uninterrupted fit bitwise with fit_rank's own init records."""
    state,train,sel,heads=start_setup(2)
    lam,ranks=1e-2,[2,3]
    ref=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'ref'/'fit')
    count,marks,real_stats=FakeBudget(),[],GH.reduced_stats
    with monkeypatch.context() as mp:
        own_start(mp)
        mp.setattr(GH,'reduced_stats',lambda *a,**k:marks.append(count.n) or real_stats(*a,**k))
        G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'count'/'fit',budget=count)
        mp.setattr(GH,'reduced_stats',real_stats)
        clock=Clock();s1=session(tmp_path/'budget',clock,limit=marks[0]+1.)
        with pytest.raises(R.BudgetInterrupted):
            G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'old'/'fit',budget=ticking(s1,clock))
        s1.close('budget_interrupted')
    saved=torch.load(next((tmp_path/'old'/'fit').glob('fit_state.*.pt')),weights_only=True)
    assert saved['phase']=='initialized' and saved['identity']['D0'] is None and saved['identity']['L0'] is None
    calls=counted_init(monkeypatch)
    s2=session(tmp_path/'budget',clock,limit=1e9)
    out=G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'old'/'fit',budget=ticking(s2,clock))
    s2.close()
    src=out[1]['init_source']
    assert not calls and src['route']=='fit_rank' and 'resumes' in src['reason'] and not src['cached']
    assert not (tmp_path/'old'/'_statistics'/'init').exists()
    assert len(list((tmp_path/'old'/'fit').glob('fit_state.*.pt')))==1
    same_fit(ref,out,True)
    same_init(out[1]['init'],ref[1]['init'],True)
    same_init(src['info'],ref[1]['init'],True)


def test_start_reuse_leaves_the_other_paths_unchanged(tmp_path,monkeypatch):
    """Fits outside the start reuse keep their start: a CG-routed fit computes fit_rank's own start (nothing stored); a rank
    increment from a prior grows the prior's D inside fit_rank (init_D with the prior excluded; no init_source, the store
    untouched); a fit with every head at r = H + Q starts from D = I (nothing to compute or store)."""
    state,train,sel,heads=start_setup(2)
    calls=counted_init(monkeypatch)
    with monkeypatch.context() as mp:
        mp.setattr(GH,'DENSE_BYTES',0)
        hs,r,l=G.head_fit(None,state,train,sel,heads,[2,2],.02,tmp_path/'cg'/'fit')
    assert r['route']=='streamed' and r['init_source']['route']=='fit_rank' and 'CG' in r['init_source']['reason']
    assert calls==[0,1] and not (tmp_path/'cg'/'_statistics'/'init').exists()
    assert r['init']==r['init_source']['info'] and all('singular_values' in x for x in r['init'])
    base=G.head_fit(None,state,train,sel,heads,[2,2],1e-2,tmp_path/'prior'/'base')
    store=sorted(p.name for p in (tmp_path/'prior'/'_statistics'/'init').iterdir())
    calls.clear()
    hs,r,l=G.head_fit(None,state,train,sel,heads,[3,3],1e-2,tmp_path/'prior'/'rank',initial=base[0])
    assert r['init_source'] is None and calls==[0,1] and all(x['excluded']==2 and x['rank']==1 for x in r['init'])
    assert r['identity']['prior'] is not None and r['solver_converged']
    assert sorted(p.name for p in (tmp_path/'prior'/'_statistics'/'init').iterdir())==store
    calls.clear()
    hs,r,l=G.head_fit(None,state,train,sel,heads,[6,6],1e-2,tmp_path/'full'/'fit')
    assert not calls and r['init_source']['route']=='fit_rank' and all(x.get('identity') for x in r['init'])
    assert not (tmp_path/'full'/'_statistics'/'init').exists()


def test_start_reuse_mixed_heads_and_an_unwritable_store(tmp_path,monkeypatch):
    """A head at r = H + Q beside a reduced head: fit_rank's D = I for the first (nothing stored for it) and init_D for the
    second (twice: start guard), reused by the next ridge, both fits bitwise equal to fit_rank's own start. A store that
    cannot be written (OSError) only costs time: the fit runs from the confirmed directions, records the error, and the
    next ridge recomputes."""
    state,train,sel,heads=start_setup(2)
    ranks=[6,2]
    calls=counted_init(monkeypatch)
    with monkeypatch.context() as mp:
        own_start(mp)
        own={lam:G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'own'/str(lam)) for lam in (1e-2,1e-3)}
    assert calls==[1,1]
    calls.clear()
    new={lam:G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'reuse'/str(lam)) for lam in (1e-2,1e-3)}
    assert calls==[1,1] and [new[l][1]['init_source']['cached'] for l in (1e-2,1e-3)]==[False,True]
    assert [h.get('identity',False) for h in new[1e-2][1]['init_source']['confirmation']['checks'][0]['heads']]==[True,False]
    z=torch.load(new[1e-3][1]['init_source']['path'],weights_only=True)
    assert z['D'][0] is None and z['strides'][0] is None and tuple(z['D'][1].shape)==(6,2)
    for lam in (1e-2,1e-3):
        same_fit(own[lam],new[lam],True)
        same_init(new[lam][1]['init'],own[lam][1]['init'],True)
        assert new[lam][1]['init'][0]==dict(head=0,rank=6,identity=True)
    calls.clear()
    def unwritable(*a,**k):
        raise OSError(28,'No space left on device')
    monkeypatch.setattr(G,'_write_start',unwritable)
    full={lam:G.head_fit(None,state,train,sel,heads,[2,3],lam,tmp_path/'full'/str(lam)) for lam in (1e-2,1e-3)}
    assert calls==[0,1,0,1]*2 and not (tmp_path/'full'/'_statistics'/'init').exists()
    for lam,(hs,r,l) in full.items():
        src=r['init_source']
        assert r['solver_converged'] and not src['cached'] and src['sha256'] is None and 'No space' in src['store_error']
        assert src['confirmation']['agree'] and src['confirmation']['computations']==2


# ============================================================================================================ start guard
def test_start_agreement_measures():
    """Start guard (2026-10-05): start_agreement judges two computations of a start in measures scaled by the head's
    cross-moment. A rotation within a pair of equal singular values (where init_D's directions are not determined) shows
    in the entrywise difference of the directions but is no deviation; the same rotation between distinct singular
    values, a singular value or a residual norm moved beyond START_AGREE_TOL, other settings, a non-finite value, a
    changed head at r = H + Q or another head count are; moves well below the tolerance are not."""
    tol=G.START_AGREE_TOL
    base=SE.random_orthonormal(6,3,seed=11)
    sv=[1.,.5,.5,.2,.1,.05]                                         # s_2 = s_3
    rec=dict(head=0,rank=3,purpose='geo-output-rank-svd|head=0|m=4|k=6|excl=0',oversample=8,power=1,
             singular_values=sv,residual=.04,probes=8,excluded=0)
    def rot(D,i,j,angle):
        X=D.clone();c,s=math.cos(angle),math.sin(angle)
        X[:,i],X[:,j]=c*D[:,i]-s*D[:,j],s*D[:,i]+c*D[:,j]
        return X
    agree=lambda D=base,**edit:G.start_agreement(([base],[rec]),([D],[dict(rec,**edit)]))
    same=agree()
    assert same['agree'] and same['tol']==tol
    assert all(same['heads'][0][k]==0. for k in ('gram','singular_values','residual_norm','directions'))
    within=agree(rot(base,1,2,1e-6))                                # not determined by init_D: not a deviation
    assert within['agree'] and within['heads'][0]['directions']>4e-7 and within['heads'][0]['gram']<=1e-15
    across=agree(rot(base,0,1,1e-9))                                # between s_1 and s_2: a deviation of the start
    assert not across['agree'] and across['heads'][0]['gram']>100*tol and across['heads'][0]['singular_values']==0.
    assert agree(singular_values=[sv[0]+1e-14]+sv[1:])['agree']
    moved=agree(singular_values=sv[:1]+[sv[1]+1e-10]+sv[2:])
    assert not moved['agree'] and abs(moved['heads'][0]['singular_values']-1e-10)<1e-15
    assert agree(residual=(math.sqrt(.04)+1e-14)**2)['agree']
    far=agree(residual=(math.sqrt(.04)+1e-10)**2)
    assert not far['agree'] and abs(far['heads'][0]['residual_norm']-1e-10)<1e-14
    for edit in (dict(purpose='geo-output-rank-svd-second|head=0|m=4|k=6|excl=0'),dict(power=2),dict(singular_values=sv[:-1]),
                 dict(singular_values=[float('nan')]+sv[1:]),dict(residual=float('inf'))):
        r=agree(**edit)
        assert not r['agree'] and 'gram' not in r['heads'][0],edit
    nan=base.clone();nan[0,0]=float('nan')
    assert not agree(nan)['agree']
    eye,ident=torch.eye(6,dtype=F64),dict(head=1,rank=6,identity=True)
    pair=lambda X:([base,X],[rec,ident])
    both=G.start_agreement(pair(eye),pair(eye.clone()))
    assert both['agree'] and both['heads'][1]['identity']
    off=eye.clone();off[0,1]=1e-15
    assert not G.start_agreement(pair(eye),pair(off))['agree']
    assert not G.start_agreement(([base],[rec]),pair(eye))['agree']


def deviating_init(monkeypatch,deviate):
    """init_D whose n-th call (from 0) returns deviate(n, D, records); records the head index of every call."""
    calls,real=[],GH.init_D
    @functools.wraps(real)
    def init(*a,**k):
        n=len(calls);calls.append(a[1])
        return deviate(n,*real(*a,**k))
    monkeypatch.setattr(GH,'init_D',init)
    return calls


def deviated(kind,size):
    """A computation deviating by `size` in one start_agreement measure: 'directions' tilts the first direction toward the
    second (distinct singular values), 'singular_values' moves the largest, 'residual' moves the residual norm."""
    def apply(D,info):
        info=dict(info)
        if kind=='directions':
            D=D.clone();D[:,0]+=size*D[:,1]
        elif kind=='singular_values':
            info['singular_values']=[info['singular_values'][0]*(1+size)]+list(info['singular_values'][1:])
        else:
            info['residual']=(math.sqrt(info['residual'])+size)**2
        return D,info
    return apply


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kind',['directions','singular_values','residual'])
@pytest.mark.parametrize('bad',[0,1])
def test_start_guard_stores_only_a_confirmed_start(tmp_path,monkeypatch,device,kind,bad):
    """Start guard (2026-10-05): when one computation of a start deviates (head 1 of computation `bad`, by 1e-8 in one
    measure, the size of the deviation one real-data computation showed), the first two computations disagree and a third
    decides: the two clean computations agree, the earlier of them is stored and starts the fit, which equals the fit from
    fit_rank's own start (bitwise on the CPU), and the deviating computation is neither stored nor used. init_source
    records the three computations, the comparisons (the deviating head beyond the tolerance, the other within it) and the
    agreeing pair; the next ridge reads the confirmed start (no init_D)."""
    state,train,sel,heads=start_setup(2,device)
    ranks,lams,exact=[2,3],(1e-2,1e-3),device=='cpu'
    with monkeypatch.context() as mp:
        own_start(mp)
        own={lam:G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'own'/str(lam)) for lam in lams}
    clean=G._compute_start(GH.HeadProblem(train,state,heads,chunk=2048),ranks,'geo-output-rank-svd')
    calls=deviating_init(monkeypatch,lambda n,D,info:deviated(kind,1e-8)(D,info) if n==2*bad+1 else (D,info))
    new={lam:G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'guard'/str(lam)) for lam in lams}
    assert calls==[0,1]*3                                           # three computations serve both ridges
    src=new[lams[0]][1]['init_source']
    conf,good=src['confirmation'],[x for x in (0,1,2) if x!=bad]
    assert src['route']=='init_store' and not src['cached'] and src['refused'] is None
    assert conf['agree'] and conf['computations']==3 and conf['pair']==good and len(conf['compute_seconds'])==3
    assert [c['pair'] for c in conf['checks']]==([[0,1],[0,2]] if bad==1 else [[0,1],[0,2],[1,2]])
    assert all(c['agree']==(c['pair']==good) for c in conf['checks'])
    measure=dict(directions='gram',singular_values='singular_values',residual='residual_norm')[kind]
    for c in conf['checks']:
        if not c['agree']:
            assert c['heads'][0]['agree'] and not c['heads'][1]['agree'] and c['heads'][1][measure]>100*G.START_AGREE_TOL
    stored=torch.load(src['path'],weights_only=True)['D']
    for x,y in zip(stored,clean[0]):
        if exact:
            assert torch.equal(x,y)
        else:
            torch.testing.assert_close(x,y.cpu(),rtol=0,atol=1e-12)
    for lam in lams:
        same_fit(own[lam],new[lam],exact)
        same_init(new[lam][1]['init'],own[lam][1]['init'],exact)
    later=new[lams[1]][1]['init_source']
    assert later['cached'] and later['confirmation']==conf and later['tensors_sha256']==src['tensors_sha256']


@pytest.mark.parametrize('device',DEVICES)
def test_start_guard_unconfirmed_start_falls_back_to_fit_ranks_own_start(tmp_path,monkeypatch,device):
    """Start guard: when no two of the START_COMPUTATIONS computations agree (each deviates differently), no directions
    are stored, only an 'unconfirmed' record of the comparisons; the fit begins from fit_rank's own start (D0 None, its
    fit state keyed so) and equals that fit (bitwise on the CPU), with fit_rank's init records and init_source route
    'fit_rank'. A later fit of that start reads the record and starts from fit_rank's own start at once (only fit_rank's
    init_D runs)."""
    state,train,sel,heads=start_setup(2,device)
    ranks,lams,exact=[2,3],(1e-2,1e-3),device=='cpu'
    with monkeypatch.context() as mp:
        own_start(mp)
        own={lam:G.head_fit(None,state,train,sel,heads,ranks,lam,tmp_path/'own'/str(lam)) for lam in lams}
    n=G.START_COMPUTATIONS
    calls=deviating_init(monkeypatch,lambda i,D,info:deviated('singular_values',1e-8*2**(i//2))(D,info)
                         if i<2*n and i%2 else (D,info))
    first=G.head_fit(None,state,train,sel,heads,ranks,lams[0],tmp_path/'guard'/str(lams[0]))
    assert calls==[0,1]*(n+1)                                       # n computations, then fit_rank's own start
    src=first[1]['init_source']
    conf=src['confirmation']
    assert src['route']=='fit_rank' and 'disagree pairwise' in src['reason'] and not src['cached']
    assert not conf['agree'] and conf['pair'] is None and conf['computations']==n and len(conf['checks'])==n*(n-1)//2
    assert all(not c['agree'] and c['heads'][0]['agree'] and not c['heads'][1]['agree'] for c in conf['checks'])
    m=Path(src['manifest']);rec=json.loads(m.read_text())
    assert rec['status']=='unconfirmed' and rec['confirmation']==conf and len(rec['info'])==n
    assert not m.with_name('directions.pt').exists()
    same_fit(own[lams[0]],first,exact)
    same_init(first[1]['init'],own[lams[0]][1]['init'],exact)
    assert src['info']==first[1]['init']
    states=list((tmp_path/'guard'/str(lams[0])).glob('fit_state.*.pt'))
    assert len(states)==1 and torch.load(states[0],weights_only=True)['identity']['D0'] is None
    done=len(calls)                                                 # (calls keeps counting: later calls do not deviate)
    later=G.head_fit(None,state,train,sel,heads,ranks,lams[1],tmp_path/'guard'/str(lams[1]))
    src=later[1]['init_source']
    assert calls[done:]==[0,1] and src['route']=='fit_rank' and 'unconfirmed' in src['reason'] and src['manifest']==str(m)
    same_fit(own[lams[1]],later,exact)
    same_init(later[1]['init'],own[lams[1]][1]['init'],exact)


@pytest.mark.parametrize('device',DEVICES)
def test_selection_omitted_audits_each_head_of_a_heads_object(device,monkeypatch):
    """The screen ends with selection_omitted(store, selection, previous, provider), `previous` a geo_heads.Heads: the audit
    runs once per head through Heads.heads. Heads.feats is a Features object and cannot be iterated; the loop over it raised
    TypeError at the end of every screen, after all fits, until 2026-10-05."""
    import pandas as pd
    from types import SimpleNamespace
    state,cache,problem=problem_of('capture',0,device)
    heads=GH.Heads(problem.feats,state.H+state.Q)
    with pytest.raises(TypeError):iter(heads.feats)
    caps=np.asarray(cache.a['capture'])
    monkeypatch.setattr(G.E,'capture_meta',
                        lambda store,captures,columns=():pd.DataFrame({'source_code':np.zeros(len(captures),int)}))
    views=pd.DataFrame({'capture_id':caps,'n_usable':np.full(len(caps),4)})
    provider=SimpleNamespace(source=lambda stream,role='fit':SimpleNamespace(views=views))
    rows=G.selection_omitted(None,cache,heads,provider)
    assert [r['length'] for r in rows]==[h.length for h in heads.heads]==[1000.,3000.]
    assert all(r['audit_captures']==len(caps) and r['distribution'] for r in rows)
