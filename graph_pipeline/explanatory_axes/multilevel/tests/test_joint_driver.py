"""Joint trial checkpoint and post-hoc contract; statistics tested separately. Budget repair (user 2026-10-05 14:06,
"connect the shared deadline and checkpoint handling before that stage starts"): the stage's shared session reaches every
HeadProblem and head fit of a joint trial, a budget stop inside a head fit resumes the uninterrupted trial exactly from the
fit state, every second is counted once, and the end of the outer loop is checkpointed."""
import ast
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
import pytest
from explanatory_axes.multilevel import joint as J,geo_heads as H,geographic as G,fit as F,synth_engine as SE,model as M
from explanatory_axes.multilevel import config as C,evaluate as EV,resources as R
from explanatory_axes.multilevel.store import sha
from .test_evaluate import make_store
from .test_fit import lab
DEVICES=['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))]


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))])
@pytest.mark.parametrize('alpha',[0.,.5])
def test_posthoc_trial_and_resume_preserve_visual_basis(lab,monkeypatch,device,alpha):
    st=SE.make_state([lab.dev.batch],H=4,Q=2,device=device)
    bank=SE.make_bank([lab.dev.batch],width=6,m=4,device=device)
    heads=H.Heads(bank.heads,6,U=list(torch.split(bank.U,4,dim=0)))
    seed=F.TrialConfig(stream='dev',H=4,Q=2)
    seed_dir=F.trial_dir(lab.store,seed);seed_dir.mkdir(parents=True,exist_ok=True)
    M.save_checkpoint(seed_dir/'state.pt',st,extra=dict(recipe=None))
    G.save_head(seed_dir/'heads.pt',heads,dict(test=True))
    cfg=F.TrialConfig(stream='dev',H=4,Q=2,alpha=alpha,beta=1,lambda_f=.01,
        heads=({'checkpoint':str(seed_dir/'heads.pt'),'sha256':sha(seed_dir/'heads.pt')},),
        init='extend:'+seed.hash(),max_passes=2 if alpha else 1)
    class Compare:
        def __init__(self,*args):pass
        def compare(self,*args,**kwargs):return dict(independent_claim=False)
    monkeypatch.setattr(G,'Comparisons',Compare)
    first=J.run_joint_trial(lab.store,cfg,device,provider=lab.prov)
    assert first['status']==('unconverged' if alpha else 'converged')
    assert first['passes']==(2 if alpha else 1)
    learned,_=F.load_state(lab.store,cfg,device=device)
    if not alpha:
        torch.testing.assert_close(learned.W,st.W,atol=0,rtol=0)
        torch.testing.assert_close(learned.B,st.B,atol=0,rtol=0)
    else:
        trace=json.loads((F.trial_dir(lab.store,cfg)/'trace.json').read_text())['trace']
        assert trace[1]['J_before']<=trace[0]['J_before']+1e-10
    second=J.run_joint_trial(lab.store,cfg,device,provider=lab.prov)
    assert first['completed']==second['completed']
    assert not first['test_accessed'] and 'selection' in first['eval']


def test_joint_capacity_extension_adds_full_space_residual_directions(lab,monkeypatch):
    state=SE.make_state([lab.dev.batch],H=4,Q=2)
    bank=SE.make_bank([lab.dev.batch],width=6,m=4)
    heads=H.Heads(bank.heads,6,U=list(torch.split(bank.U,4,dim=0)))
    seed=F.TrialConfig(stream='dev',H=4,Q=2)
    directory=F.trial_dir(lab.store,seed);directory.mkdir(parents=True,exist_ok=True)
    M.save_checkpoint(directory/'state.pt',state,extra=dict(recipe=None))
    G.save_head(directory/'heads.pt',heads,dict(test=True))
    cfg=F.TrialConfig(stream='dev',H=6,Q=2,alpha=0.,beta=1.,lambda_f=.01,
        heads=({'checkpoint':str(directory/'heads.pt'),'sha256':sha(directory/'heads.pt')},),
        init='extend:'+seed.hash(),max_passes=1)
    class Compare:
        def __init__(self,*args):pass
        def compare(self,*args,**kwargs):return dict(independent_claim=False)
    monkeypatch.setattr(G,'Comparisons',Compare)
    result=J.run_joint_trial(lab.store,cfg,provider=lab.prov)
    assert result['status']=='converged'
    grown,_=F.load_state(lab.store,cfg)
    assert grown.H==6 and grown.Q==2 and grown.heads.width==8
    torch.testing.assert_close(grown.W[:,:4],state.W,atol=0,rtol=0)
    torch.testing.assert_close(state.W.T@grown.W[:,4:],torch.zeros((4,2),dtype=torch.float64),atol=1e-10,rtol=0)
    extension=json.loads((F.trial_dir(lab.store,cfg)/'capacity_extension.json').read_text())
    assert extension['added']==2 and len(extension['eigenvalues'])==2


# ============================================================================================================ budget
class Clock:
    """A test clock: time moves only at budget checks (ticking), so every boundary lands at a known block."""
    def __init__(self):self.t=0.
    def __call__(self):return self.t


def session(path,clock,limit):
    """A budget session on <path>/resources.json under the test clock (no heartbeat, no storage reserve)."""
    return R.Session(Path(path)/'resources.json',path,limit_seconds=limit,clock=clock,heartbeat_s=None,reserve_bytes=0,
                     every_s=1e18)


def ticking(s,clock):
    """The session with one test second per check (the session itself is unchanged)."""
    class T:
        def check(self,*a,**k):
            clock.t+=1.;return s.check(*a,**k)
        def __getattr__(self,name):return getattr(s,name)
    return T()


class Counting:
    """The check interface of a session without a limit: counts the checks and records their reserves."""
    def __init__(self):self.n=0;self.reserves=[]
    def check(self,reserve=None,need_seconds=0.):
        self.n+=1;self.reserves.append(reserve)


class NoCompare:
    def __init__(self,*args):pass
    def compare(self,*args,**kwargs):return dict(independent_claim=False)


def rank_trial(lab,device,alpha=.5,max_passes=3,rank=3):
    """A joint configuration from a visual seed (H = 4, Q = 2) with rank-form seed heads (rank 3 < H + Q = 6, so every
    head fit alternates on the statistics path), and put(store), which writes the visual seed into a store. The seed heads
    live outside the stores, so the configuration and its hash are the same in every store."""
    st=SE.make_state([lab.dev.batch],H=4,Q=2,device=device)
    bank=SE.make_bank([lab.dev.batch],width=6,m=4,device=device)
    g=torch.Generator().manual_seed(17)
    L=[(.3*torch.randn(h.m,rank,generator=g,dtype=torch.float64)).to(device) for h in bank.heads]
    D=[SE.random_orthonormal(6,rank,seed=29+b,device=device) for b in range(len(bank.heads))]
    path=lab.tmp/f'seed_heads_{device}_{alpha}_{rank}.pt'
    G.save_head(path,H.Heads(bank.heads,6,L=L,D=D),dict(test=True))
    seed=F.TrialConfig(stream='dev',H=4,Q=2)
    def put(store):
        d=F.trial_dir(store,seed);d.mkdir(parents=True,exist_ok=True)
        M.save_checkpoint(d/'state.pt',st,extra=dict(recipe=None))
    cfg=F.TrialConfig(stream='dev',H=4,Q=2,alpha=alpha,beta=1,lambda_f=.01,
                      heads=({'checkpoint':str(path),'sha256':sha(path)},),init='extend:'+seed.hash(),max_passes=max_passes)
    return cfg,put


def same_trial(a,b,store_a,store_b,cfg,device,tol=0.):
    """Two finished joint trials agree: status, reason and passes; every trace row (J before the pass and its bound after
    the W / B step, B and W acceptance, the head objective); the final W, B, L and D; the selection evaluation and losses.
    Bitwise at tol = 0 (the CPU), with every head-fit trace row (cycle, refresh flag, accepted D steps, returned L,
    objectives). Else within `tol` relative, without the per-cycle structure: on CUDA, three uninterrupted runs of the same
    trial differ by up to 4e-8 relative in their head objectives (RTX 5090, 2026-10-05), resumed or not."""
    exact=tol==0.
    def num(x,y):
        if x is None or y is None:return x is None and y is None
        return x==y if exact else abs(x-y)<=tol*max(1.,abs(x))
    ta,tb=(json.loads((Path(r['dir'])/'trace.json').read_text()) for r in (a,b))
    assert (ta['status'],ta['reason'],len(ta['trace']))==(tb['status'],tb['reason'],len(tb['trace']))
    for ra,rb in zip(ta['trace'],tb['trace']):
        assert (ra['pass_'],ra['B_accepted'],ra['W_accepted'])==(rb['pass_'],rb['B_accepted'],rb['W_accepted'])
        assert num(ra['J_before'],rb['J_before']) and num(ra['J_after_upper_bound'],rb['J_after_upper_bound'])
        assert all(num(ra['head'][k],rb['head'][k]) for k in ('E','G','penalty'))
        if exact:
            row=lambda t:(t['cycle'],bool(t.get('final_L')),t.get('d_accepted'),t.get('L_returned'))
            assert [row(t) for t in ra['head_trace']]==[row(t) for t in rb['head_trace']]
            for s,t in zip(ra['head_trace'],rb['head_trace']):
                assert num(s.get('E_after_L'),t.get('E_after_L')) and num(s.get('E_after_D'),t.get('E_after_D'))
    assert (a['status'],a['reason'],a['passes'])==(b['status'],b['reason'],b['passes'])
    sa,_=F.load_state(store_a,cfg,device=device);sb,_=F.load_state(store_b,cfg,device=device)
    for x,y in zip([sa.W,sa.B]+sa.heads.L+sa.heads.D,[sb.W,sb.B]+sb.heads.L+sb.heads.D):
        if exact:assert torch.equal(x,y)
        else:torch.testing.assert_close(x,y,rtol=tol,atol=tol)
    assert all(num(a['eval']['selection'][k],b['eval']['selection'][k]) for k in ('T','S','R_T'))
    la,lb=(np.load(Path(r['dir'])/'losses'/'selection_G.npy') for r in (a,b))
    if exact:np.testing.assert_array_equal(la,lb)
    else:np.testing.assert_allclose(la,lb,rtol=tol,atol=tol)


@pytest.mark.parametrize('device',DEVICES)
def test_budget_stop_inside_a_joint_head_fit_resumes_the_uninterrupted_trial(lab,monkeypatch,device):
    """A joint trial given the stage's shared session stops at a block boundary in the middle of the head fit of its second
    outer pass: the BudgetInterrupted propagates with a checkpoint in that pass's head_fits/pass-002/, no done.json is
    written, trace.json says budget_interrupted (resumable) and the trial checkpoint holds the first pass only. The rerun
    continues from that pass and the head fit from its fit state (its second attempt, not a restart) and reproduces the
    trial run without any session: status, every trace row, W, B, L, D, objectives and selection losses (bitwise on the
    CPU). The record sums both sessions exactly and the trial units only attribute time: nothing is counted twice."""
    monkeypatch.setattr(G,'Comparisons',NoCompare)
    cfg,put=rank_trial(lab,device)
    ref_store,count_store=make_store(lab.tmp/'ref'),make_store(lab.tmp/'count')
    for s in (lab.store,ref_store,count_store):put(s)
    ref=J.run_joint_trial(ref_store,cfg,device,provider=lab.prov)                 # no session: nothing is checked
    assert ref['passes']==3 and ref['status']=='unconverged' and ref['reason']=='outer pass boundary reached'
    second=json.loads((Path(ref['dir'])/'trace.json').read_text())['trace'][1]['head_trace']
    assert len(second)>3 and second[0]['cg']['route']=='dense'                   # cycles of the statistics path
    real=H.fit_rank
    clock,fits=Clock(),[]                                                         # the checks of each head fit
    def counted(*a,**k):
        start=clock.t;out=real(*a,**k);fits.append((start,clock.t));return out
    monkeypatch.setattr(H,'fit_rank',counted)
    s0=session(lab.tmp/'count_budget',clock,1e9)
    assert J.run_joint_trial(count_store,cfg,device,provider=lab.prov,budget=ticking(s0,clock))['passes']==3
    s0.close()
    assert len(fits)==3 and fits[1][1]-fits[1][0]>=6
    half=(fits[1][1]-fits[1][0])//2
    # The limit is set when the second head fit starts (so it falls in its middle whatever the earlier passes took).
    clock,budget,calls=Clock(),lab.tmp/'budget',[]
    s1=session(budget,clock,1e9)
    def second_fit(*a,**k):
        calls.append(1)
        if len(calls)==2:s1.limit=clock.t+half
        return real(*a,**k)
    monkeypatch.setattr(H,'fit_rank',second_fit)
    with pytest.raises(R.BudgetInterrupted) as hit:
        with s1.unit(cfg.hash(),kind='trial'):
            J.run_resilient_joint(lab.store,cfg,device,lab.prov,budget=ticking(s1,clock))
    s1.close('budget_interrupted')
    monkeypatch.setattr(H,'fit_rank',real)
    limit=s1.limit
    d=F.trial_dir(lab.store,cfg)
    assert len(calls)==2 and clock.t==limit and hit.value.reason=='time'
    assert Path(hit.value.checkpoint).is_relative_to(d/'head_fits'/'pass-002') and not (d/'done.json').exists()
    trace=json.loads((d/'trace.json').read_text())
    assert trace['status']=='budget_interrupted' and trace['resumable'] and trace['accepted_passes']==1
    extra=torch.load(d/'checkpoint.pt',weights_only=True)['extra']
    assert len(extra['trace'])==1 and extra.get('ended') is None
    state_file,=(d/'head_fits'/'pass-002').glob('fit_state.*.pt')
    saved=torch.load(state_file,weights_only=True)                               # inside the alternation (cycle cap
    assert saved['phase']=='stats' and saved['cycle']>1 and not saved['converged'] and saved['attempts']==1   # 100000)
    assert not (d/'head_fits'/'pass-001'/'statistics').exists()                  # scratch once the first fit returned
    assert json.loads((budget/'resources.json').read_text())['seconds']==limit
    s2=session(budget,clock,1e9)
    with s2.unit(cfg.hash(),kind='trial'):
        res=J.run_resilient_joint(lab.store,cfg,device,lab.prov,budget=ticking(s2,clock))
    s2.close()
    saved=torch.load(state_file,weights_only=True)
    assert saved['phase']=='final' and saved['converged'] and saved['attempts']==2    # resumed from its state
    assert len(list((d/'head_fits').glob('pass-*/fit_state.*.pt')))==3 and not list((d/'head_fits').glob('*/statistics'))
    same_trial(res,ref,lab.store,ref_store,cfg,device,tol=0. if device=='cpu' else 1e-6)
    rec=json.loads((budget/'resources.json').read_text())
    assert rec['seconds']==clock.t>limit and sum(s['seconds'] for s in rec['sessions'])==rec['seconds']
    assert [s['status'] for s in rec['sessions']]==['budget_interrupted','closed']
    units=[e for e in rec['events'] if e.get('kind')=='trial']
    assert [u['status'] for u in units]==['budget_interrupted','completed'] and sum(u['seconds'] for u in units)==clock.t
    stop,=[e for e in rec['events'] if e.get('kind')=='interruption']
    assert stop['label']==cfg.hash() and stop['reason']=='time' and stop['used']==limit


@pytest.mark.parametrize('alpha',[0.,.5])
def test_every_joint_head_problem_checks_the_shared_deadline(lab,monkeypatch,alpha):
    """No head problem of a joint trial runs without the deadline: given a session, every HeadProblem the trial builds
    (the head fit of each outer pass and the selection evaluation) carries the session's check, every check of the trial
    uses the full limit (reserve 0), and every fit_rank call keeps its fit state and statistics under
    head_fits/pass-<n>/ of the trial. Without a session nothing is checked (callers without one, as before); the fits
    keep their states all the same."""
    monkeypatch.setattr(G,'Comparisons',NoCompare)
    made,fits,real=[],[],H.fit_rank
    class Recording(H.HeadProblem):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);made.append(self)
    monkeypatch.setattr(H,'HeadProblem',Recording)
    monkeypatch.setattr(H,'fit_rank',lambda *a,**k:fits.append(k) or real(*a,**k))
    cfg,put=rank_trial(lab,'cpu',alpha=alpha,max_passes=2)
    put(lab.store)
    budget=Counting()
    r=J.run_joint_trial(lab.store,cfg,'cpu',provider=lab.prov,budget=budget)
    d=Path(r['dir'])
    assert r['passes']==(1 if alpha==0 else 2) and len(fits)==r['passes'] and len(made)==r['passes']+1
    assert all(p.check is not None for p in made) and budget.n>len(made) and set(budget.reserves)=={0.}
    n=budget.n;made[-1].check()
    assert budget.n==n+1 and budget.reserves[-1]==0.
    for i,k in enumerate(fits):
        assert k['state']==d/'head_fits'/f'pass-{i+1:03d}'/'fit_state'
        assert k['stats_dir']==d/'head_fits'/f'pass-{i+1:03d}'/'statistics'
        assert len(list((d/'head_fits'/f'pass-{i+1:03d}').glob('fit_state.*.pt')))==1
    made.clear();fits.clear()
    other=J.run_joint_trial(lab.store,replace(cfg,lambda_f=.02),'cpu',provider=lab.prov)
    assert other['passes']>=1 and made and all(p.check is None for p in made) and all(k['state'] is not None for k in fits)


def _calls(path,name):
    """Every call of `name` (a function or attribute name) in a source file, as ast.Call nodes."""
    tree=ast.parse(Path(path).read_text())
    named=lambda f:(isinstance(f,ast.Name) and f.id==name) or (isinstance(f,ast.Attribute) and f.attr==name)
    return [n for n in ast.walk(tree) if isinstance(n,ast.Call) and named(n.func)]


def test_joint_and_stage_code_hand_the_deadline_to_every_head_problem():
    """Static guard over the source (paths no test reaches included): every HeadProblem that joint.py builds gets a
    `check`, every fit_rank call there a fit-state prefix and a statistics directory, and the formal stage and the
    preliminary stage hand their shared session to the screen and to every joint trial (`budget=`) and seed their joint
    trials from geographic_campaign.joint_seed (one file, stable across reruns of the screen)."""
    from explanatory_axes.multilevel import geographic_campaign as GC
    keywords=lambda c:{k.arg for k in c.keywords}
    problems=_calls(J.__file__,'HeadProblem')
    assert len(problems)==2 and all('check' in keywords(c) for c in problems)
    fits=_calls(J.__file__,'fit_rank')
    assert len(fits)==1 and {'state','stats_dir'}<=keywords(fits[0])
    prep=Path(C.GP).parent/'scripts'/'one_off'/'mlaxes_geo_prep_20261004.py'
    for path in (GC.__file__,prep):
        calls=_calls(path,'screen')+_calls(path,'run_resilient_joint')
        assert len(calls)==2 and all('budget' in keywords(c) for c in calls),path
        assert len(_calls(path,'joint_seed'))==1,path
    assert not _calls(GC.__file__,'HeadProblem') and not _calls(GC.__file__,'Tranche')


@pytest.mark.parametrize('alpha',[0.,.5])
def test_interruption_in_the_selection_evaluation_runs_no_further_pass(lab,monkeypatch,alpha):
    """The end of the outer loop is checkpointed: a stop at the first block of the selection losses (the selection
    HeadProblem's check) resumes into the evaluation, never into another outer pass or head fit, and reproduces the
    uninterrupted trial. alpha = 0: the post-hoc trial keeps its single pass; alpha > 0: the registered stopping rule (met
    after two passes here: test-scale convergence values) is not re-entered."""
    monkeypatch.setattr(G,'Comparisons',NoCompare)
    if alpha:
        monkeypatch.setitem(C.CONTRACT['convergence_passes'],'value',1)
        monkeypatch.setitem(C.CONTRACT['convergence_rel'],'value',1e9)
    cfg,put=rank_trial(lab,'cpu',alpha=alpha,max_passes=4)
    ref_store,count_store=make_store(lab.tmp/'ref'),make_store(lab.tmp/'count')
    for s in (lab.store,ref_store,count_store):put(s)
    ref=J.run_joint_trial(ref_store,cfg,'cpu',provider=lab.prov)
    assert ref['status']=='converged' and ref['passes']==(1 if alpha==0 else 2)
    counting,at,real_eval=Counting(),{},EV.evaluate_state
    def marked(*a,**k):
        at.setdefault('n',counting.n);return real_eval(*a,**k)
    monkeypatch.setattr(EV,'evaluate_state',marked)
    J.run_joint_trial(count_store,cfg,'cpu',provider=lab.prov,budget=counting)
    monkeypatch.setattr(EV,'evaluate_state',real_eval)
    limit=at['n']+1                          # the check before the evaluation is at['n']; the first loss block follows
    assert limit<=counting.n
    clock=Clock();s1=session(lab.tmp/'budget',clock,limit)
    with pytest.raises(R.BudgetInterrupted) as hit:
        J.run_joint_trial(lab.store,cfg,'cpu',provider=lab.prov,budget=ticking(s1,clock))
    s1.close('budget_interrupted')
    d=F.trial_dir(lab.store,cfg)
    assert clock.t==limit and hit.value.checkpoint==str(d/'checkpoint.pt')
    extra=torch.load(d/'checkpoint.pt',weights_only=True)['extra']
    assert extra['ended']==dict(status=ref['status'],reason=ref['reason']) and len(extra['trace'])==ref['passes']
    assert not (d/'done.json').exists() and json.loads((d/'trace.json').read_text())['status']=='budget_interrupted'
    fits,real=[],H.fit_rank
    monkeypatch.setattr(H,'fit_rank',lambda *a,**k:fits.append(1) or real(*a,**k))
    s2=session(lab.tmp/'budget',clock,1e9)
    res=J.run_joint_trial(lab.store,cfg,'cpu',provider=lab.prov,budget=ticking(s2,clock))
    s2.close()
    assert not fits                                                  # no further outer pass on resume
    same_trial(res,ref,lab.store,ref_store,cfg,'cpu')
