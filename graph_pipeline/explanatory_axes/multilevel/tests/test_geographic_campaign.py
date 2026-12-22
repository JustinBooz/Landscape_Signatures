"""Promotion guards must protect fidelity, S and independent G evidence jointly. Budget repair (user 2026-10-05 14:06,
"connect the shared deadline and checkpoint handling before that stage starts"): the formal stage on the smoke generation
accrues to one shared session, hands its deadline to every head problem, stops resumably at a budget boundary inside a
joint head fit (no receipt, a status record, a distinct exit status) and resumes to the receipt of an uninterrupted run."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from explanatory_axes.multilevel import geographic_campaign as G
from explanatory_axes.multilevel import config as C,fit as F,geographic as GE,geo_heads as GH,joint as J,resources as R
from explanatory_axes.multilevel import search as S
from .test_evaluate import make_store
from .test_fit import MemoryProvider,lab
from explanatory_axes.multilevel.store import sha
from .test_joint_driver import Clock,session,ticking


@pytest.mark.parametrize('fidelity,s_loss,geo,expected',[
    (.96,0.,True,True),(.94,0.,True,False),(.96,.02,True,False),(.96,0.,False,False)])
def test_joint_promotion_requires_each_registered_guard(tmp_path,monkeypatch,fidelity,s_loss,geo,expected):
    (tmp_path/'losses').mkdir();np.save(tmp_path/'losses'/'selection_G.npy',np.zeros(3))
    row=dict(converged=True,D_eval=1.,R_T=fidelity,T=1-fidelity,S=.1+s_loss,
             config=dict(H=64),dir=str(tmp_path))
    visual=dict(D_eval=1.,S=.1)
    monkeypatch.setattr(G.SEL,'pair',lambda *a:dict(se=.01,inference_status='eligible'))
    class Compare:
        def compare(self,*a):return dict(provisional_positive=geo,supported=geo)
    result=G.admissible(row,visual,None,None,Compare(),np.ones(3),np.ones(3),dict(target_met=True))
    assert result['admissible']==expected
    assert result['confirmed_comparison']==expected


def test_unresolved_inference_is_only_provisional(tmp_path,monkeypatch):
    (tmp_path/'losses').mkdir();np.save(tmp_path/'losses'/'selection_G.npy',np.zeros(3))
    row=dict(converged=True,D_eval=1.,R_T=.8,T=.2,S=.1,config=dict(H=128),dir=str(tmp_path))
    monkeypatch.setattr(G.SEL,'pair',lambda *a:dict(se=.01,inference_status='unresolved'))
    class Compare:
        def compare(self,*a):return dict(provisional_positive=True,supported=False)
    result=G.admissible(row,dict(D_eval=1.,S=.1),None,None,Compare(),np.ones(3),np.ones(3),
                        dict(target_met=False,H=128,T_best=.195))
    assert result['admissible'] and not result['confirmed_comparison']
    row['config']['H']=64
    assert not G.admissible(row,dict(D_eval=1.,S=.1),None,None,Compare(),np.ones(3),np.ones(3),
                            dict(target_met=False,H=128,T_best=.195))['admissible']


# ============================================================================================================ formal stage
class FakeCompare:
    """Comparisons without a block design (a synthetic store has none): every capture verified, every candidate a
    provisional positive that never advances or is supported."""
    def __init__(self,store,selection):self.verified=np.ones(selection.N,bool);self.design=None
    def compare(self,*a,**k):return dict(advance=False,supported=False,provisional_positive=True)


def captures_ledger(store,*streams):
    """captures_partition.parquet (position == capture_id) covering the captures of `streams`."""
    n=max(int(np.max(s.batch.capture)) for s in streams)+1
    pd.DataFrame(dict(capture_id=np.arange(n,dtype=np.int64),source_code=(np.arange(n)%3).astype(np.int8),
                      group_id=np.arange(n)//2,creator_id=np.full(n,-1),identity_stratum=(np.arange(n)%2).astype(np.int8))
                 ).to_parquet(store.out/'captures_partition.parquet')


def smoke_stage(lab,monkeypatch,run):
    """The formal geographic_fit stage on smoke-generation stores (C.GEN_SMOKE with placeholder amendments, outputs in the
    test's directory): a StoreProvider stand-in serves the lab's dev stream as the full fitting stream 'fit'; the stage's
    session is a test-clock session (run['clock'], run['limit']) on the stage's own record, recorded in run['opened'];
    comparisons that need a block design are stubbed; test-scale grids (one alpha, one lambda_a, one ridge) and the
    registered joint stopping rule met after two passes. Returns new_store(name): a store with the visual nominee (H = 4,
    closed form), its visual_fit record, the dependence endpoints, the partitions receipt and the captures ledger, written
    as the upstream stages would."""
    class Provider(MemoryProvider):
        def __init__(self,store=None,fit_batch=1024,eval_batch=1024,**kw):
            super().__init__([lab.dev,lab.sel]);self.fit_batch,self.eval_batch,self._src=fit_batch,eval_batch,{}
        def source(self,stream,role='fit'):return super().source('dev' if stream=='fit' else stream,role)
        def moments(self,stream):return super().moments('dev' if stream=='fit' else stream)
    monkeypatch.setattr(F,'StoreProvider',Provider)
    monkeypatch.setattr(GE,'Comparisons',FakeCompare)
    monkeypatch.setattr(G.SEL,'pair',lambda *a,**k:dict(se=.01,inference_status='eligible'))
    monkeypatch.setattr(GE.L,'lambda_f_grid',lambda n:[.01])
    monkeypatch.setattr(S,'ALPHA_JOINT',[.5]);monkeypatch.setattr(S,'LA_GRID',[.01])
    monkeypatch.setitem(C.CONTRACT['convergence_passes'],'value',1)
    monkeypatch.setitem(C.CONTRACT['convergence_rel'],'value',1e9)
    def opened(path,storage,**kw):
        s=session(Path(path).parent,run['clock'],run['limit'])
        run['opened'].append(dict(path=Path(path),storage=Path(storage),kw=kw,session=s))
        return ticking(s,run['clock'])
    monkeypatch.setattr(R,'open_session',opened)
    def new_store(name):
        store=make_store(lab.tmp/name,name=C.GEN_SMOKE)
        vcfg=F.TrialConfig(stream='fit',H=4,init='pca',max_passes=3).canonical()
        rec=F.run_trial(store,vcfg,provider=Provider(),controls=())
        assert rec['status']=='converged'
        nominee=dict(S.summary_of(dict(rec,dir=str(F.trial_dir(store,vcfg)))),config=vcfg.as_dict())
        (store.out/'production').mkdir(parents=True,exist_ok=True)
        (store.out/'production'/'visual_production.json').write_text(json.dumps(dict(visual_nomination=nominee,
            completed=[dict(config=vcfg.as_dict(),hash=vcfg.hash())])))
        end=store.out/'dependence'/'endpoints.json';end.parent.mkdir(parents=True,exist_ok=True)
        end.write_text(json.dumps(dict(result=dict(lower_percentile_m=9000.,upper_percentile_m=15000.))))
        store.receipt_path('partitions').write_text(json.dumps(dict(split_sha256='smoke-test-split')))
        captures_ledger(store,lab.dev,lab.sel)
        store.verify=lambda *a,**k:None          # the visual_fit and dependence receipts are not built here
        return store
    return new_store


def same_campaign(a,b):
    """Two runs of the stage reach the same receipt (stage, counts, extra, bindings, code, product files) and the same
    report and ledger: every trial's tag, status, passes, T, S, R_T, G and decision, and its configuration up to the seed
    heads and initialization (they name each store's own files). Times, paths and session records are per run."""
    (sa,ra,pa),(sb,rb,pb)=a,b
    for k in ('stage','generation','counts','extra','placeholder','amendment_modes','binding_sha256','split_sha256','code'):
        assert ra[k]==rb[k],k
    assert sorted(Path(p).name for p in ra['products'])==sorted(Path(p).name for p in rb['products'])
    def row(r):
        d=r.get('decision') or {}
        return (r['tag'],r['trial_status'],r['converged'],r['passes'],r['T'],r['S'],r['R_T'],r['D_eval'],r.get('G'),
                r.get('G_scope'),d.get('admissible'),d.get('confirmed_comparison'),d.get('fidelity'),d.get('S_within_one_SE'),
                {k:v for k,v in r['config'].items() if k not in ('heads','init')})
    la,lb=(json.loads((s.out/'geographic_production'/'ledger.json').read_text()) for s in (sa,sb))
    assert [row(r) for r in la]==[row(r) for r in lb]
    for k in ('status','all_trials','edges','fidelity_reference','claims_frozen','calibration_accessed','test_accessed'):
        assert pa[k]==pb[k],k
    for k in ('posthoc','exploratory_best','joint_nomination'):
        assert (pa[k] is None)==(pb[k] is None) and (pa[k] is None or row(pa[k])==row(pb[k])),k
    sel=lambda c:(c['key'],c['lengths'],c['ranks'],c['lambda_f'],c['G_all'],c['G_verified'],c['solver_converged'])
    assert sel(pa['head_screen']['config'])==sel(pb['head_screen']['config'])


def test_formal_stage_budget_stop_is_resumable_and_reaches_the_uninterrupted_receipt(lab,monkeypatch):
    """The formal geographic_fit stage on the smoke generation, end to end: control, the real screen, the post-hoc trial,
    the alpha > 0 joint trials with their residual-capacity extensions, beta sweep, penalty cycles, edges and receipt. One
    shared session per run (opened on the stage's resources.json with the preliminary stage's arguments) accrues all its
    time, and every HeadProblem the stage builds carries its deadline check. A time limit in the middle of the head fit of
    the second outer pass of the first alpha > 0 joint trial stops the stage resumably: SystemExit with
    EXIT_BUDGET_INTERRUPTED, no geographic_fit receipt and no report (release cannot proceed without geography),
    geographic_fit_status.json says budget_interrupted with the trial and the record's seconds, the trial's trace says
    budget_interrupted. A rerun at the same exhausted limit (what an immediate retry does) stops again at its first check
    and changes nothing; the rerun with a larger limit reuses the screen and the finished trials, resumes that head fit
    from its fit state and writes the receipt and report of the uninterrupted run; the record sums all sessions exactly."""
    run=dict(opened=[]);new_store=smoke_stage(lab,monkeypatch,run)
    args=SimpleNamespace(device='cpu',card=None,threads=2);threads=torch.get_num_threads()
    made,real_problem=[],GH.HeadProblem
    class Recording(real_problem):
        def __init__(self,*x,**k):
            super().__init__(*x,**k);made.append(self.check is not None)
    monkeypatch.setattr(GH,'HeadProblem',Recording)
    real_joint,real_fit=J.run_resilient_joint,GH.fit_rank
    inside,marks=dict(alpha=None,cfg=None),[]
    def joint(store,cfg,*x,**k):
        inside.update(alpha=cfg.alpha,cfg=cfg)
        try:return real_joint(store,cfg,*x,**k)
        finally:inside.update(alpha=None,cfg=None)
    def fit(*x,**k):                     # joint head fits of alpha > 0 trials: (trial, start, end) on the run's clock
        t0=run['clock'].t
        if inside['alpha'] and run.get('stop_at')==len(marks):
            run['opened'][-1]['session'].limit=t0+run['half'];run['stopped']=inside['cfg']
        out=real_fit(*x,**k)
        if inside['alpha']:marks.append((inside['cfg'],t0,run['clock'].t))
        return out
    monkeypatch.setattr(J,'run_resilient_joint',joint);monkeypatch.setattr(GH,'fit_rank',fit)
    try:
        # Both visual nominees at the stage's thread count (built at 3 and 2 threads, two uninterrupted runs differ by
        # 4e-16 from the first residual-capacity trial on; at equal counts they agree bitwise, 2026-10-05).
        torch.set_num_threads(2);a=new_store('a');run.update(clock=Clock(),limit=1e9)
        report_a=G.run(a,args)
        receipt_a=a.read_receipt('geographic_fit')
        assert report_a['status']=='Training/selection campaign complete; final model not yet confirmed'
        assert receipt_a['counts']['trials']==report_a['all_trials']>=8 and report_a['joint_nomination'] is not None
        assert json.loads((a.out/'geographic_production'/G.STATUS_FILE).read_text())['status']=='completed'
        o,=run['opened']
        assert o['path']==a.out/'geographic_production'/'resources.json' and o['storage']==F.trials_root(a) and not o['kw']
        assert made and all(made)                                                 # every HeadProblem carries the deadline
        assert marks[1][0]==marks[0][0] and marks[1][2]-marks[1][1]>=4            # the second pass of the first trial
        # b: the limit falls in the middle of that head fit (set when it starts)
        torch.set_num_threads(2);b=new_store('b')
        run.update(clock=Clock(),limit=1e9,stop_at=1,half=(marks[1][2]-marks[1][1])//2);marks.clear()
        with pytest.raises(SystemExit) as hit:
            G.run(b,args)
        run.pop('stop_at');stopped=run['stopped']
        assert hit.value.code==G.EXIT_BUDGET_INTERRUPTED==79
        limit=run['clock'].t
        gp=b.out/'geographic_production'
        assert not b.receipt_path('geographic_fit').exists() and not (gp/'geographic_production.json').exists()
        st=json.loads((gp/G.STATUS_FILE).read_text())
        assert st['status']=='budget_interrupted' and st['resumable'] and not st['receipt_written'] and st['exit_code']==79
        assert st['budget_reason']=='time' and st['used_seconds']==limit and st['head_screen_status']=='completed'
        assert st['trial']['tag']=='initial_beta_one' and st['trial']['started'] and st['trial']['hash']==stopped.hash()
        trial_dir=F.trial_dir(b,stopped)
        assert json.loads((trial_dir/'trace.json').read_text())['status']=='budget_interrupted'
        state_file,=(trial_dir/'head_fits'/'pass-002').glob('fit_state.*.pt')
        assert torch.load(state_file,weights_only=True)['attempts']==1 and st['checkpoint']
        rec=json.loads((gp/'resources.json').read_text())
        assert rec['seconds']==limit==st['resources']['seconds'] and [s['status'] for s in rec['sessions']]==['budget_interrupted']
        seed=sha(gp/G.JOINT_SEED);assert st['trial']['config']['heads'][0]['sha256']==seed
        # an immediate retry at the same (exhausted) limit stops at its first check
        run.update(limit=limit)
        with pytest.raises(SystemExit) as again:
            G.run(b,args)
        assert again.value.code==79 and run['clock'].t==limit+1 and not b.receipt_path('geographic_fit').exists()
        assert torch.load(state_file,weights_only=True)['attempts']==1
        run.update(limit=1e9)
        report_b=G.run(b,args)
        receipt_b=b.read_receipt('geographic_fit')
        assert json.loads((gp/G.STATUS_FILE).read_text())['status']=='completed'
        assert torch.load(state_file,weights_only=True)['attempts']==2    # the head fit resumed from its state
        assert sha(gp/G.JOINT_SEED)==seed                                 # the joint seed survived the screen's reruns
        rec=json.loads((gp/'resources.json').read_text())
        assert rec['seconds']==run['clock'].t and sum(s['seconds'] for s in rec['sessions'])==rec['seconds']
        assert [s['status'] for s in rec['sessions']]==['budget_interrupted','budget_interrupted','completed']
        same_campaign((a,receipt_a,report_a),(b,receipt_b,report_b))
    finally:
        torch.set_num_threads(threads)


def test_joint_seed_survives_reruns_of_the_screen(lab):
    """The joint trials' seed (joint_seed, shared by the formal and the preliminary stage): the screen's selected heads in
    their own file, written once and kept, file and sha256, while the screen selects the same heads and configuration,
    whatever the screen writes into its own selected_heads.pt (whose record changes on every run: attempts, reuse
    flags); a changed model or configuration rewrites it. The file loads as a joint trial loads its seed."""
    from explanatory_axes.multilevel import synth_engine as SE
    from explanatory_axes.multilevel.store import sha
    bank=SE.make_bank([lab.dev.batch],width=6,m=4)
    g=torch.Generator().manual_seed(5)
    model=lambda s:GH.Heads(bank.heads,6,L=[s*torch.randn(h.m,3,generator=g,dtype=torch.float64) for h in bank.heads],
                            D=[SE.random_orthonormal(6,3,seed=40+b) for b in range(len(bank.heads))])
    heads,other=model(.3),model(.5)
    directory=lab.tmp/'geographic_production';selected=directory/'head_screen'/'selected_heads.pt'
    screen=dict(config=dict(key='k',lengths=[15000.],ranks=[3],lambda_f=.01))
    GE.save_head(selected,heads,dict(configuration=dict(screen['config'],attempts=1,reused=False)))
    seed=G.joint_seed(directory,screen)
    path=directory/G.JOINT_SEED
    assert seed==dict(checkpoint=str(path),sha256=sha(path),lengths=[15000.],ranks=[3])
    loaded,extra=GE.load_head(seed['checkpoint'],'cpu')
    assert all(torch.equal(x,y) for x,y in zip(loaded.L+loaded.D,heads.L+heads.D)) and extra['key']=='k'
    stamp=path.stat().st_mtime_ns
    GE.save_head(selected,heads,dict(configuration=dict(screen['config'],attempts=2,reused=True)))   # the screen's rerun
    assert sha(selected)!=seed['sha256'] and G.joint_seed(directory,screen)==seed and path.stat().st_mtime_ns==stamp
    GE.save_head(selected,other,dict(configuration=dict(screen['config'],attempts=3,reused=False)))
    changed=G.joint_seed(directory,screen)
    assert changed['sha256']!=seed['sha256']
    moved=G.joint_seed(directory,dict(config=dict(screen['config'],lambda_f=.1)))
    assert moved['sha256'] not in (seed['sha256'],changed['sha256'])
